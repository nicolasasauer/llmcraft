//! `settings`, `chats`, `token`, `commands` und `call`: was LLM Craft speichert,
//! und der allgemeine Zugang zum Befehlsregister.

use crate::ui;
use anyhow::{Result, bail};
use clap::Subcommand;
use llmc_commands::secrets::{self, TokenSource};
use llmc_commands::{ChatIdArgs, ChatsListArgs, Ctx, MessageState, Registry, SettingsSetArgs, Think};
use llmc_core::{GpuMode, Role};
use llmc_l10n::{fp, t};
use std::io::{IsTerminal, Read};

#[derive(Subcommand)]
pub enum SettingsCmd {
    /// Shows the settings and where they are stored
    Show,
    /// Changes settings; options left out keep their value
    Set {
        /// Interface language: auto, or a code such as de
        #[arg(long)]
        language: Option<String>,
        /// Folder for downloaded models; empty for the suite's shared model folder
        #[arg(long)]
        models_dir: Option<String>,
        /// Default chat model, as backend/id
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        system_prompt: Option<String>,
        #[arg(long)]
        temperature: Option<f64>,
        /// Default context length in tokens; 0 leaves it to the backend
        #[arg(long)]
        context_length: Option<u32>,
        /// auto, max or off
        #[arg(long, value_parser = ["auto", "max", "off"])]
        gpu: Option<String>,
        /// auto, on or off
        #[arg(long, value_parser = ["auto", "on", "off"])]
        think: Option<String>,
    },
}

pub async fn settings(ctx: &Ctx, cmd: Option<SettingsCmd>, json: bool) -> Result<i32> {
    let report = match cmd {
        None | Some(SettingsCmd::Show) => llmc_commands::settings_get(ctx, Default::default()).await?,
        Some(SettingsCmd::Set { language, models_dir, model, system_prompt, temperature, context_length, gpu, think }) => {
            let args = SettingsSetArgs {
                language,
                models_dir,
                model,
                system_prompt,
                temperature,
                context_length,
                gpu: gpu.map(|g| match g.as_str() {
                    "max" => GpuMode::Max,
                    "off" => GpuMode::Off,
                    _ => GpuMode::Auto,
                }),
                think: think.map(|v| match v.as_str() {
                    "on" => Think::On,
                    "off" => Think::Off,
                    _ => Think::Auto,
                }),
            };
            llmc_commands::settings_set(ctx, args).await?
        }
    };
    if json {
        ui::print_json(&report)?;
        return Ok(0);
    }
    let row = |label: &str, value: String| println!("  {:<18}{value}", ui::dim(label));
    let s = &report.settings;
    row(t("File"), report.file.clone().unwrap_or_else(|| t("in memory only").into()));
    row(t("Model folder"), report.models_dir.clone());
    row(t("Language"), s.general.language.clone());
    row(t("Model"), if s.chat.model.is_empty() { "—".into() } else { s.chat.model.clone() });
    row(t("System prompt"), if s.chat.system_prompt.is_empty() { "—".into() } else { s.chat.system_prompt.clone() });
    row(t("Temperature"), format!("{:.2}", s.chat.temperature));
    row(t("Context"), if s.chat.context_length == 0 { t("default").into() } else { fp("{n} tokens", &[("n", &s.chat.context_length.to_string())]) });
    row(t("GPU"), format!("{:?}", s.chat.gpu).to_lowercase());
    row(t("Reasoning"), format!("{:?}", s.chat.think).to_lowercase());
    for p in &report.problems {
        println!("{}", ui::yellow(p));
    }
    Ok(0)
}

#[derive(Subcommand)]
pub enum ChatsCmd {
    /// Lists the stored chats, the most recent first
    List,
    /// Shows a stored chat
    Show { id: String },
    /// Deletes a stored chat
    Delete { id: String },
}

pub async fn chats(ctx: &Ctx, cmd: Option<ChatsCmd>, json: bool) -> Result<i32> {
    match cmd {
        None | Some(ChatsCmd::List) => {
            let list = llmc_commands::chats_list(ctx, ChatsListArgs::default()).await?;
            if json {
                ui::print_json(&list)?;
                return Ok(0);
            }
            if list.is_empty() {
                println!("{}", t("No stored chats. `llmcraft-cli run <model> --chat new` starts one."));
                return Ok(0);
            }
            let rows: Vec<Vec<String>> = list.iter().map(|c| vec![c.id.clone(), c.messages.to_string(), c.model.clone(), c.title.clone()]).collect();
            ui::table(&[t("Chat"), t("Messages"), t("Model"), t("Title")], &rows);
        }
        Some(ChatsCmd::Show { id }) => {
            let chat = llmc_commands::chats_get(ctx, ChatIdArgs { id }).await?;
            if json {
                ui::print_json(&chat)?;
                return Ok(0);
            }
            println!("{} {}", ui::bold(&chat.title), ui::dim(&format!("· {} · {}", chat.model, chat.id)));
            for m in &chat.messages {
                println!();
                let who = match m.role {
                    Role::User => t("You"),
                    Role::Assistant => t("Model"),
                    Role::System => t("System"),
                };
                println!("{}", ui::bold(who));
                if !m.text.is_empty() {
                    println!("{}", m.text);
                }
                if m.state != MessageState::Complete {
                    println!("{}", ui::yellow(t("interrupted – the answer is incomplete")));
                }
                if let Some(e) = &m.error {
                    println!("{} {e}", ui::red(t("Error:")));
                }
            }
        }
        Some(ChatsCmd::Delete { id }) => {
            let r = llmc_commands::chats_delete(ctx, ChatIdArgs { id: id.clone() }).await?;
            if json {
                ui::print_json(&r)?;
            } else if r.deleted {
                println!("{}", fp("Chat {id} deleted.", &[("id", &id)]));
            } else {
                bail!("{}", fp("there is no chat {id}", &[("id", &id)]));
            }
        }
    }
    Ok(0)
}

#[derive(Subcommand)]
pub enum TokenCmd {
    /// Says whether a Hugging Face token is set and where it comes from
    Status,
    /// Stores the Hugging Face token in the system keychain; reads it from stdin
    Set,
    /// Removes the Hugging Face token from the system keychain
    Clear,
}

pub async fn token(ctx: &Ctx, cmd: Option<TokenCmd>, json: bool) -> Result<i32> {
    match cmd {
        None | Some(TokenCmd::Status) => {}
        Some(TokenCmd::Set) => {
            if std::io::stdin().is_terminal() {
                eprintln!("{}", t("Paste the Hugging Face token and press Enter (it is stored in the system keychain):"));
            }
            let mut input = String::new();
            if std::io::stdin().is_terminal() {
                std::io::stdin().read_line(&mut input)?;
            } else {
                std::io::stdin().read_to_string(&mut input)?;
            }
            let stored = tokio::task::spawn_blocking(move || secrets::set_hf_token(&input)).await?;
            if let Err(e) = stored {
                bail!("{}", fp("the token could not be stored: {reason}", &[("reason", &e)]));
            }
        }
        Some(TokenCmd::Clear) => {
            llmc_commands::secrets::token_clear(ctx, Default::default()).await?;
        }
    }
    let status = llmc_commands::secrets::token_status(ctx, Default::default()).await?;
    if json {
        ui::print_json(&status)?;
        return Ok(0);
    }
    match status.source {
        TokenSource::Environment => ui::ok(t("token from HF_TOKEN (for gated repos)")),
        TokenSource::Keychain => ui::ok(t("token from the keychain (for gated repos)")),
        TokenSource::None => ui::hint(t("no Hugging Face token is set")),
    }
    if let Some(e) = &status.keychain_error {
        ui::hint(&fp("the keychain cannot be read: {reason}", &[("reason", e)]));
    }
    Ok(0)
}

/// `commands`: das Befehlsregister auflisten.
pub fn commands(json: bool) -> Result<i32> {
    let specs = Registry::with_defaults().list();
    if json {
        ui::print_json(&specs)?;
        return Ok(0);
    }
    let rows: Vec<Vec<String>> = specs
        .iter()
        .map(|s| {
            vec![
                s.id.to_string(),
                serde_json::to_value(s.effect).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default(),
                s.title.to_string(),
            ]
        })
        .collect();
    ui::table(&[t("Command"), t("Effect"), t("Title")], &rows);
    println!();
    println!("{}", ui::dim(t("Run one: llmcraft-cli call <command> --args '{\"key\": \"value\"}'")));
    Ok(0)
}

/// `call`: einen Befehl des Registers mit JSON-Parametern ausführen. Das Ergebnis ist immer JSON.
pub async fn call(ctx: &Ctx, id: &str, args: Option<String>) -> Result<i32> {
    let args = match args.as_deref() {
        None => serde_json::Value::Null,
        Some("-") => {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            serde_json::from_str(&s)?
        }
        Some(s) => serde_json::from_str(s)?,
    };
    match Registry::with_defaults().run(id, args, ctx).await {
        Ok(v) => {
            ui::print_json(&v)?;
            Ok(0)
        }
        Err(e) => {
            ui::print_json(&e)?;
            Ok(1)
        }
    }
}
