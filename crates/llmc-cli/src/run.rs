//! `run`: mit einem Modell chatten, einmalig (`--prompt`) oder interaktiv.
//!
//! Die Antwort geht nach stdout, alles andere (Phasen, Denkschritte,
//! Messwerte) nach stderr, damit sich die Antwort sauber weiterleiten lässt.
//! Mit `--json` kommt jedes Ereignis als eigene JSON-Zeile.

use crate::ui;
use anyhow::Result;
use clap::Args;
use llmc_commands::{ChatArgs, Ctx, Progress};
use llmc_core::{ChatMessage, Event, GpuMode, Metrics, Phase, Role};
use llmc_l10n::{fp, t};
use std::io::{IsTerminal, Read, Write};
use tokio::io::{AsyncBufReadExt, BufReader};

#[derive(Args)]
pub struct RunArgs {
    /// The model: backend/id or a unique name (`llmcraft-cli models`)
    pub model: String,
    /// One question; `-` reads it from stdin. Without it: an interactive chat
    #[arg(short, long)]
    pub prompt: Option<String>,
    /// System prompt
    #[arg(long)]
    pub system: Option<String>,
    /// Store the chat: `new` starts one, an id from `llmcraft-cli chats` continues it
    #[arg(long)]
    pub chat: Option<String>,
    #[arg(long)]
    pub temperature: Option<f32>,
    #[arg(long)]
    pub top_p: Option<f32>,
    #[arg(long)]
    pub max_tokens: Option<u32>,
    #[arg(long)]
    pub seed: Option<u64>,
    /// Context length in tokens (default 8192)
    #[arg(long)]
    pub ctx: Option<u32>,
    /// How much of the model goes to the GPU: auto, max, off
    #[arg(long, default_value = "auto", value_parser = parse_gpu)]
    pub gpu: GpuMode,
    /// Ask for reasoning
    #[arg(long, conflicts_with = "no_think")]
    pub think: bool,
    /// Turn reasoning off
    #[arg(long)]
    pub no_think: bool,
    /// Do not show reasoning (it is still generated when the model reasons)
    #[arg(long)]
    pub hide_reasoning: bool,
}

pub fn parse_gpu(s: &str) -> Result<GpuMode, String> {
    match s {
        "auto" => Ok(GpuMode::Auto),
        "max" => Ok(GpuMode::Max),
        "off" => Ok(GpuMode::Off),
        _ => Err("allowed: auto, max, off".into()),
    }
}

/// Der Verlauf einer Sitzung: im Speicher, oder als gespeicherter Chat.
struct History {
    messages: Vec<ChatMessage>,
    /// Gespeicherter Chat (`new` vor der ersten Antwort, danach seine ID).
    chat: Option<String>,
}

pub async fn run(ctx: &Ctx, args: RunArgs, json: bool) -> Result<i32> {
    let result = session(ctx, &args, json).await;
    ctx.engine.shutdown().await;
    result
}

async fn session(ctx: &Ctx, args: &RunArgs, json: bool) -> Result<i32> {
    let mut history = History { messages: Vec::new(), chat: args.chat.clone() };

    if let Some(p) = &args.prompt {
        let prompt = if p == "-" {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            s
        } else {
            p.clone()
        };
        return Ok(if turn(ctx, args, &mut history, prompt, json).await? { 0 } else { 1 });
    }

    if !std::io::stdin().is_terminal() && !json {
        // Eingabe aus einer Pipe ohne --prompt: als eine Frage behandeln.
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s)?;
        return Ok(if turn(ctx, args, &mut history, s, json).await? { 0 } else { 1 });
    }

    eprintln!("{}", ui::dim(&fp("Chat with {model} · /new clears the history · /quit or Ctrl+D ends", &[("model", &args.model)])));
    let mut stdin = BufReader::new(tokio::io::stdin()).lines();
    loop {
        eprint!("{} ", ui::bold(">"));
        std::io::stderr().flush().ok();
        let line = tokio::select! {
            l = stdin.next_line() => l?,
            _ = tokio::signal::ctrl_c() => None,
        };
        let Some(line) = line else { break };
        let line = line.trim();
        match line {
            "" => continue,
            "/ende" | "/exit" | "/quit" => break,
            "/neu" | "/new" => {
                history.messages.clear();
                if history.chat.is_some() {
                    history.chat = Some(llmc_commands::NEW_CHAT.into());
                }
                eprintln!("{}", ui::dim(t("History cleared.")));
                continue;
            }
            _ => {}
        }
        turn(ctx, args, &mut history, line.to_string(), json).await?;
    }
    Ok(0)
}

/// Was die Ausgabe einer Antwort über deren Verlauf wissen muss.
#[derive(Default)]
struct Printer {
    started: bool,
    in_reasoning: bool,
    waited: u32,
    ends_with_newline: bool,
}

impl Printer {
    fn event(&mut self, ev: &Event, json: bool, hide_reasoning: bool) -> Result<()> {
        if json {
            println!("{}", serde_json::to_string(ev)?);
            return Ok(());
        }
        match ev {
            Event::Status { phase, note } => {
                if !self.started && !matches!(phase, Phase::Generating | Phase::Queued) {
                    let text = match note {
                        Some(n) => format!("· {} – {n}", t(phase.label())),
                        None => format!("· {}", t(phase.label())),
                    };
                    eprintln!("{}", ui::dim(&text));
                }
            }
            Event::Heartbeat => {
                self.waited += 10;
                if !self.started {
                    eprintln!("{}", ui::dim(&fp("· still computing ({n} s)", &[("n", &self.waited.to_string())])));
                }
            }
            Event::Reasoning { text } => {
                self.started = true;
                if !hide_reasoning {
                    if !self.in_reasoning {
                        eprint!("{} ", ui::dim(t("[reasoning]")));
                        self.in_reasoning = true;
                    }
                    eprint!("{}", ui::dim(text));
                    std::io::stderr().flush().ok();
                }
            }
            Event::Delta { text } => {
                self.started = true;
                if self.in_reasoning {
                    eprintln!();
                    eprintln!();
                    self.in_reasoning = false;
                }
                print!("{text}");
                std::io::stdout().flush().ok();
                if !text.is_empty() {
                    self.ends_with_newline = text.ends_with('\n');
                }
            }
            Event::Done { metrics } => {
                if !self.ends_with_newline {
                    println!();
                }
                eprintln!("{}", ui::dim(&metrics_line(metrics)));
            }
            // Der Fehler kommt auch als Ergebnis des Befehls und wird dort gemeldet.
            Event::Error { .. } => {}
        }
        Ok(())
    }
}

/// Eine Frage, eine Antwort. `false`, wenn es einen Fehler gab oder abgebrochen wurde.
async fn turn(ctx: &Ctx, args: &RunArgs, history: &mut History, prompt: String, json: bool) -> Result<bool> {
    let stored = history.chat.is_some();
    let chat_args = ChatArgs {
        model: args.model.clone(),
        // Ein gespeicherter Chat bringt seinen Verlauf selbst mit.
        messages: if stored { Vec::new() } else { history.messages.clone() },
        prompt: Some(prompt.clone()),
        system: args.system.clone(),
        chat: history.chat.clone(),
        temperature: args.temperature,
        top_p: args.top_p,
        max_tokens: args.max_tokens,
        seed: args.seed,
        context_length: args.ctx,
        gpu: args.gpu,
        think: if args.think {
            Some(true)
        } else if args.no_think {
            Some(false)
        } else {
            None
        },
    };

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let ctx = ctx.clone().with_progress(tx);
    let answer = llmc_commands::chat(&ctx, chat_args);
    tokio::pin!(answer);
    let mut printer = Printer::default();
    let result = loop {
        tokio::select! {
            biased;
            Some(p) = rx.recv() => {
                if let Progress::Chat { event } = p {
                    printer.event(&event, json, args.hide_reasoning)?;
                }
            }
            r = &mut answer => break r,
            _ = tokio::signal::ctrl_c() => {
                eprintln!("\n{}", ui::yellow(t("cancelled")));
                return Ok(false);
            }
        }
    };
    // Was der Befehl kurz vor seinem Ende noch gemeldet hat.
    while let Ok(p) = rx.try_recv() {
        if let Progress::Chat { event } = p {
            printer.event(&event, json, args.hide_reasoning)?;
        }
    }
    match result {
        Ok(r) => {
            if stored {
                history.chat = r.chat;
            } else {
                history.messages.push(ChatMessage::new(Role::User, prompt));
                history.messages.push(ChatMessage::new(Role::Assistant, r.answer));
            }
            Ok(true)
        }
        Err(e) => {
            if !json {
                if printer.started {
                    println!();
                }
                eprintln!("{} {e}", ui::red(t("Error:")));
            }
            Ok(false)
        }
    }
}

fn seconds(ms: f64) -> String {
    format!("{:.1}", ms / 1000.0)
}

fn metrics_line(m: &Metrics) -> String {
    let mut parts = Vec::new();
    if let Some(v) = m.tokens_per_second.get() {
        parts.push(fp("{n} tokens/s", &[("n", &format!("{v:.1}"))]));
    }
    if let Some(n) = m.completion_tokens.get() {
        parts.push(fp("{n} tokens", &[("n", &n.to_string())]));
    }
    if let Some(n) = m.prompt_tokens.get() {
        parts.push(match m.prompt_tokens_per_second.get() {
            Some(r) => fp("prompt {n} at {rate}/s", &[("n", &n.to_string()), ("rate", &format!("{r:.0}"))]),
            None => fp("prompt {n}", &[("n", &n.to_string())]),
        });
    }
    if let Some(v) = m.time_to_first_token_ms.get() {
        parts.push(fp("first token after {n} s", &[("n", &seconds(*v))]));
    }
    if let Some(v) = m.load_ms.get().filter(|v| **v >= 100.0) {
        parts.push(fp("loading {n} s", &[("n", &seconds(*v))]));
    }
    if let Some(v) = m.total_ms.get() {
        parts.push(fp("total {n} s", &[("n", &seconds(*v))]));
    }
    if let Some(r) = m.stop_reason.get().filter(|r| r.as_str() != "stop" && r.as_str() != "eosFound") {
        parts.push(fp("end: {reason}", &[("reason", r)]));
    }
    format!("[{}]", parts.join(" · "))
}
