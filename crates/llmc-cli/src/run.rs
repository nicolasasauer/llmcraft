//! `run`: mit einem Modell chatten, einmalig (`--prompt`) oder interaktiv.
//!
//! Die Antwort geht nach stdout, alles andere (Phasen, Denkschritte,
//! Messwerte) nach stderr, damit sich die Antwort sauber weiterleiten lässt.
//! Mit `--json` kommt jedes Ereignis als eigene JSON-Zeile.

use crate::ui;
use anyhow::{anyhow, Result};
use clap::Args;
use futures_util::StreamExt;
use llmc_core::{ChatMessage, ChatRequest, Event, GpuMode, LoadOptions, Metrics, Phase, Role, Sampling};
use llmc_engine::{Engine, ModelEntry};
use std::io::{IsTerminal, Read, Write};
use tokio::io::{AsyncBufReadExt, BufReader};

#[derive(Args)]
pub struct RunArgs {
    /// Modell: backend/id oder eindeutiger Name (`llmcraft-cli models`)
    pub model: String,
    /// Einmalige Frage; `-` liest sie von stdin. Ohne: interaktiver Chat
    #[arg(short, long)]
    pub prompt: Option<String>,
    /// System-Prompt
    #[arg(long)]
    pub system: Option<String>,
    #[arg(long)]
    pub temperature: Option<f32>,
    #[arg(long)]
    pub top_p: Option<f32>,
    /// Nur die k wahrscheinlichsten Tokens; 0 = aus
    #[arg(long)]
    pub top_k: Option<u32>,
    /// Mindestanteil an der höchsten Wahrscheinlichkeit; 0 = aus
    #[arg(long)]
    pub min_p: Option<f32>,
    /// Wiederholungsstrafe; 1 = aus
    #[arg(long)]
    pub repeat_penalty: Option<f32>,
    /// Fenster der Wiederholungsstrafe in Tokens
    #[arg(long)]
    pub repeat_last_n: Option<u32>,
    #[arg(long)]
    pub max_tokens: Option<u32>,
    #[arg(long)]
    pub seed: Option<u64>,
    /// Kontextlänge in Tokens (Vorgabe 8192)
    #[arg(long)]
    pub ctx: Option<u32>,
    /// GPU-Anteil: auto, max, off
    #[arg(long, default_value = "auto", value_parser = parse_gpu)]
    pub gpu: GpuMode,
    /// Denkschritte anfordern
    #[arg(long, conflicts_with = "no_think")]
    pub think: bool,
    /// Denkschritte abschalten
    #[arg(long)]
    pub no_think: bool,
    /// Denkschritte nicht anzeigen (sie werden trotzdem erzeugt, wenn das Modell denkt)
    #[arg(long)]
    pub hide_reasoning: bool,
}

pub(crate) fn parse_gpu(s: &str) -> Result<GpuMode, String> {
    match s {
        "auto" => Ok(GpuMode::Auto),
        "max" => Ok(GpuMode::Max),
        "off" => Ok(GpuMode::Off),
        _ => Err("erlaubt: auto, max, off".into()),
    }
}

pub async fn run(args: RunArgs, json: bool) -> Result<i32> {
    sampling(&args).validate().map_err(|e| anyhow!(e))?;
    let engine = Engine::with_defaults();
    let model = engine.resolve(&args.model).await.map_err(|e| anyhow!(e))?;
    let result = session(&engine, &model, &args, json).await;
    engine.shutdown().await;
    result
}

fn sampling(args: &RunArgs) -> Sampling {
    Sampling {
        temperature: args.temperature,
        top_p: args.top_p,
        top_k: args.top_k,
        min_p: args.min_p,
        repeat_penalty: args.repeat_penalty,
        repeat_last_n: args.repeat_last_n,
        max_tokens: args.max_tokens,
        seed: args.seed,
        stop: Vec::new(),
    }
}

async fn session(engine: &Engine, model: &ModelEntry, args: &RunArgs, json: bool) -> Result<i32> {
    let mut history: Vec<ChatMessage> = Vec::new();
    if let Some(s) = &args.system {
        history.push(ChatMessage::new(Role::System, s.clone()));
    }

    if let Some(p) = &args.prompt {
        let prompt = if p == "-" {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            s
        } else {
            p.clone()
        };
        history.push(ChatMessage::new(Role::User, prompt));
        return Ok(match turn(engine, model, args, &history, json).await? {
            Some(_) => 0,
            None => 1,
        });
    }

    if !std::io::stdin().is_terminal() && !json {
        // Eingabe aus einer Pipe ohne --prompt: als eine Frage behandeln.
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s)?;
        history.push(ChatMessage::new(Role::User, s));
        return Ok(if turn(engine, model, args, &history, json).await?.is_some() { 0 } else { 1 });
    }

    eprintln!(
        "{}",
        ui::dim(&format!("Chat mit {} · /neu leert den Verlauf · /ende oder Strg+D beendet", model.full_name()))
    );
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
                history.retain(|m| m.role == Role::System);
                eprintln!("{}", ui::dim("Verlauf geleert."));
                continue;
            }
            _ => {}
        }
        history.push(ChatMessage::new(Role::User, line));
        match turn(engine, model, args, &history, json).await? {
            Some(answer) => history.push(ChatMessage::new(Role::Assistant, answer)),
            // Fehlgeschlagene Frage nicht im Verlauf behalten.
            None => {
                history.pop();
            }
        }
    }
    Ok(0)
}

/// Eine Frage, eine Antwort. `None`, wenn es einen Fehler gab.
async fn turn(
    engine: &Engine,
    model: &ModelEntry,
    args: &RunArgs,
    history: &[ChatMessage],
    json: bool,
) -> Result<Option<String>> {
    let req = ChatRequest {
        model: model.id.clone(),
        messages: history.to_vec(),
        sampling: sampling(args),
        load: LoadOptions { context_length: args.ctx, gpu: args.gpu, keep_alive: None },
        think: if args.think {
            Some(true)
        } else if args.no_think {
            Some(false)
        } else {
            None
        },
        tools: Vec::new(),
    };

    let stream = engine.chat(model, req);
    tokio::pin!(stream);
    let mut answer = String::new();
    let mut started = false;
    let mut in_reasoning = false;
    let mut waited = 0u32;
    let mut out = std::io::stdout();

    loop {
        let ev = tokio::select! {
            ev = stream.next() => ev,
            _ = tokio::signal::ctrl_c() => {
                eprintln!("\n{}", ui::yellow("abgebrochen"));
                return Ok(None);
            }
        };
        let Some(ev) = ev else {
            eprintln!("{}", ui::red("Antwortstrom endete ohne Abschluss"));
            return Ok(None);
        };
        if json {
            println!("{}", serde_json::to_string(&ev)?);
        }
        match ev {
            Event::Status { phase, note } => {
                if !json && !started && !matches!(phase, Phase::Generating | Phase::Queued) {
                    let text = match note {
                        Some(n) => format!("· {} – {n}", phase.label()),
                        None => format!("· {}", phase.label()),
                    };
                    eprintln!("{}", ui::dim(&text));
                }
            }
            Event::Heartbeat => {
                waited += 10;
                if !json && !started {
                    eprintln!("{}", ui::dim(&format!("· rechnet noch ({waited} s)")));
                }
            }
            Event::Reasoning { text } => {
                started = true;
                if !json && !args.hide_reasoning {
                    if !in_reasoning {
                        eprint!("{}", ui::dim("[denkt] "));
                        in_reasoning = true;
                    }
                    eprint!("{}", ui::dim(&text));
                    std::io::stderr().flush().ok();
                }
            }
            Event::Delta { text } => {
                started = true;
                if !json {
                    if in_reasoning {
                        eprintln!();
                        eprintln!();
                        in_reasoning = false;
                    }
                    print!("{text}");
                    out.flush().ok();
                }
                answer.push_str(&text);
            }
            Event::ToolCall { call } => {
                started = true;
                if !json {
                    eprintln!("{}", ui::dim(&format!("[Tool] {}({})", call.name, call.arguments)));
                }
            }
            Event::ToolResult { .. } | Event::ApprovalNeeded { .. } => {}
            Event::Done { metrics } => {
                if !json {
                    if !answer.ends_with('\n') {
                        println!();
                    }
                    eprintln!("{}", ui::dim(&metrics_line(&metrics)));
                }
                return Ok(Some(answer));
            }
            Event::Error { message } => {
                if !json {
                    if started {
                        println!();
                    }
                    eprintln!("{} {message}", ui::red("Fehler:"));
                }
                return Ok(None);
            }
        }
    }
}

fn metrics_line(m: &Metrics) -> String {
    let mut parts = Vec::new();
    if let Some(t) = m.tokens_per_second.get() {
        parts.push(format!("{t:.1} Tokens/s"));
    }
    if let Some(n) = m.completion_tokens.get() {
        parts.push(format!("{n} Tokens"));
    }
    if let Some(n) = m.prompt_tokens.get() {
        let rate = m.prompt_tokens_per_second.get().map(|r| format!(" mit {r:.0}/s")).unwrap_or_default();
        parts.push(format!("Prompt {n}{rate}"));
    }
    if let Some(t) = m.time_to_first_token_ms.get() {
        parts.push(format!("erstes Token nach {:.1} s", t / 1000.0));
    }
    if let Some(t) = m.load_ms.get().filter(|t| **t >= 100.0) {
        parts.push(format!("Laden {:.1} s", t / 1000.0));
    }
    if let Some(t) = m.total_ms.get() {
        parts.push(format!("gesamt {:.1} s", t / 1000.0));
    }
    if let Some(r) = m.stop_reason.get().filter(|r| r.as_str() != "stop" && r.as_str() != "eosFound") {
        parts.push(format!("Ende: {r}"));
    }
    format!("[{}]", parts.join(" · "))
}
