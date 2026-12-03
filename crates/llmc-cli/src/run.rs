//! `run`: mit einem Modell chatten, einmalig (`--prompt`) oder interaktiv.
//!
//! Die Antwort geht nach stdout, alles andere (Phasen, Denkschritte,
//! Messwerte) nach stderr, damit sich die Antwort sauber weiterleiten lässt.
//! Mit `--json` kommt jedes Ereignis als eigene JSON-Zeile.
//!
//! Mit `--chat` landet der Verlauf in der Chat-Datenbank (`llmc-store`): die
//! Frage vor dem Senden, die Antwort laufend fortgeschrieben.

use crate::ui;
use anyhow::{anyhow, Result};
use clap::Args;
use futures_util::StreamExt;
use llmc_core::{ChatMessage, ChatRequest, Event, GpuMode, LoadOptions, Metrics, Phase, Role, Sampling};
use llmc_engine::{Engine, ModelEntry};
use llmc_store::{AnswerWriter, ChatId, RequestSettings, Status, Store};
use std::io::{IsTerminal, Read, Write};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, BufReader};

#[derive(Args)]
pub struct RunArgs {
    /// Modell: backend/id oder eindeutiger Name (`llmcraft-cli models`).
    /// Bei `--chat <nummer>` ohne Angabe: das Modell des Chats
    #[arg(required_unless_present = "chat")]
    pub model: Option<String>,
    /// In einen gespeicherten Chat schreiben: Nummer zum Fortsetzen
    /// (`llmcraft-cli chats`) oder `neu` für einen neuen
    #[arg(long, value_parser = parse_chat)]
    pub chat: Option<ChatSel>,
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

#[derive(Clone, Copy)]
pub enum ChatSel {
    New,
    Id(ChatId),
}

fn parse_chat(s: &str) -> Result<ChatSel, String> {
    match s {
        "neu" | "new" => Ok(ChatSel::New),
        _ => s.parse().map(ChatSel::Id).map_err(|_| "erlaubt: Nummer eines Chats oder `neu`".into()),
    }
}

pub async fn run(args: RunArgs, json: bool) -> Result<i32> {
    sampling(&args).validate().map_err(|e| anyhow!(e))?;
    // Gespeicherten Chat zuerst prüfen: sein Modell gilt, wenn keins genannt ist.
    let saved = match args.chat {
        None => None,
        Some(sel) => {
            let store = Arc::new(Store::open_default()?);
            store.recover_interrupted()?;
            let chat = match sel {
                ChatSel::New => None,
                ChatSel::Id(id) => {
                    Some(store.chat(id)?.ok_or_else(|| anyhow!("Chat {id} gibt es nicht (`llmcraft-cli chats`)"))?)
                }
            };
            Some((store, chat))
        }
    };
    let name = match (&args.model, saved.as_ref().and_then(|(_, c)| c.as_ref())) {
        (Some(m), _) => m.clone(),
        (None, Some(c)) => c.model.clone(),
        (None, None) => return Err(anyhow!("Modell fehlt")),
    };

    let engine = Engine::with_defaults();
    let model = engine.resolve(&name).await.map_err(|e| anyhow!(e))?;
    let result = match open_conv(saved, &model, &args) {
        Ok(conv) => session(&engine, &model, &args, conv, json).await,
        Err(e) => Err(e),
    };
    engine.shutdown().await;
    result
}

fn open_conv(saved: Option<(Arc<Store>, Option<llmc_store::Chat>)>, model: &ModelEntry, args: &RunArgs) -> Result<Conv> {
    let Some((store, chat)) = saved else {
        let mut history = Vec::new();
        if let Some(s) = &args.system {
            history.push(ChatMessage::new(Role::System, s.clone()));
        }
        return Ok(Conv::Memory(history));
    };
    let full = model.full_name();
    let id = match chat {
        Some(c) => {
            if c.model != full {
                store.set_model(c.id, &full)?;
            }
            if let Some(s) = &args.system {
                store.set_system_prompt(c.id, Some(s))?;
            }
            c.id
        }
        None => store.create_chat(&full, args.system.as_deref())?,
    };
    eprintln!("{}", ui::dim(&format!("Chat {id} (gespeichert)")));
    Ok(Conv::Stored { store, chat: id })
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

/// Sampling, Ladeoptionen und Denkschritte einer Anfrage; im gespeicherten
/// Chat stehen sie bei jeder Antwort.
fn settings(args: &RunArgs) -> RequestSettings {
    RequestSettings {
        sampling: sampling(args),
        load: LoadOptions { context_length: args.ctx, gpu: args.gpu, keep_alive: None },
        think: if args.think {
            Some(true)
        } else if args.no_think {
            Some(false)
        } else {
            None
        },
    }
}

/// Der Verlauf: nur im Speicher oder in der Chat-Datenbank.
enum Conv {
    Memory(Vec<ChatMessage>),
    Stored { store: Arc<Store>, chat: ChatId },
}

impl Conv {
    /// Nimmt eine Frage auf und liefert die Nachrichten für die Anfrage. Im
    /// gespeicherten Chat steht die Frage danach schon in der Datenbank.
    fn ask(
        &mut self,
        question: String,
        model: &ModelEntry,
        settings: &RequestSettings,
    ) -> Result<(Vec<ChatMessage>, Option<AnswerWriter>)> {
        match self {
            Conv::Memory(h) => {
                h.push(ChatMessage::new(Role::User, question));
                Ok((h.clone(), None))
            }
            Conv::Stored { store, chat } => {
                let q = store.add_user_message(*chat, &question)?;
                let history = store.prompt_history(*chat)?;
                let a = store.begin_answer(*chat, q, &model.full_name(), settings)?;
                Ok((history, Some(AnswerWriter::new(store.clone(), a))))
            }
        }
    }

    /// Ergebnis der Antwort. Im Speicher: gescheiterte Frage wieder entfernen.
    /// Die Datenbank hält beides selbst fest.
    fn answered(&mut self, answer: Option<String>) {
        if let Conv::Memory(h) = self {
            match answer {
                Some(a) => h.push(ChatMessage::new(Role::Assistant, a)),
                None => {
                    h.pop();
                }
            }
        }
    }

    /// `/neu`: leerer Verlauf; im gespeicherten Chat ein neuer Chat.
    fn reset(&mut self, model: &ModelEntry) -> Result<()> {
        match self {
            Conv::Memory(h) => {
                h.retain(|m| m.role == Role::System);
                eprintln!("{}", ui::dim("Verlauf geleert."));
            }
            Conv::Stored { store, chat } => {
                let sys = store.chat(*chat)?.and_then(|c| c.system_prompt);
                *chat = store.create_chat(&model.full_name(), sys.as_deref())?;
                eprintln!("{}", ui::dim(&format!("Neuer Chat {chat} (gespeichert).")));
            }
        }
        Ok(())
    }

    /// Bei einem fortgesetzten Chat: Zahl der Nachrichten und Nummer.
    fn continues(&self) -> Option<(usize, ChatId)> {
        match self {
            Conv::Memory(_) => None,
            Conv::Stored { store, chat } => Some((store.messages(*chat).map(|m| m.len()).unwrap_or(0), *chat)),
        }
    }
}

async fn session(engine: &Engine, model: &ModelEntry, args: &RunArgs, mut conv: Conv, json: bool) -> Result<i32> {

    if let Some(p) = &args.prompt {
        let prompt = if p == "-" {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            s
        } else {
            p.clone()
        };
        let (history, writer) = conv.ask(prompt, model, &settings(args))?;
        return Ok(match turn(engine, model, args, &history, writer, json).await? {
            Some(_) => 0,
            None => 1,
        });
    }

    if !std::io::stdin().is_terminal() && !json {
        // Eingabe aus einer Pipe ohne --prompt: als eine Frage behandeln.
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s)?;
        let (history, writer) = conv.ask(s, model, &settings(args))?;
        return Ok(if turn(engine, model, args, &history, writer, json).await?.is_some() { 0 } else { 1 });
    }

    eprintln!(
        "{}",
        ui::dim(&format!("Chat mit {} · /neu leert den Verlauf · /ende oder Strg+D beendet", model.full_name()))
    );
    if let Some((n, id)) = conv.continues().filter(|(n, _)| *n > 0) {
        eprintln!("{}", ui::dim(&format!("Setzt Chat {id} fort ({n} Nachrichten, `llmcraft-cli chats show {id}`).")));
    }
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
                conv.reset(model)?;
                continue;
            }
            _ => {}
        }
        let (history, writer) = conv.ask(line.to_string(), model, &settings(args))?;
        let answer = turn(engine, model, args, &history, writer, json).await?;
        conv.answered(answer);
    }
    Ok(0)
}

/// Eine Frage, eine Antwort. `None`, wenn es einen Fehler gab. Mit `writer`
/// wird die Antwort laufend in die Chat-Datenbank geschrieben.
async fn turn(
    engine: &Engine,
    model: &ModelEntry,
    args: &RunArgs,
    history: &[ChatMessage],
    mut writer: Option<AnswerWriter>,
    json: bool,
) -> Result<Option<String>> {
    let answer = stream_answer(engine, model, args, history, writer.as_mut(), json).await;
    if let Some(e) = writer.as_ref().and_then(|w| w.write_error()) {
        eprintln!("{} {e}", ui::yellow("Nicht gespeichert:"));
    }
    answer
}

async fn stream_answer(
    engine: &Engine,
    model: &ModelEntry,
    args: &RunArgs,
    history: &[ChatMessage],
    mut writer: Option<&mut AnswerWriter>,
    json: bool,
) -> Result<Option<String>> {
    let st = settings(args);
    let req = ChatRequest {
        model: model.id.clone(),
        messages: history.to_vec(),
        sampling: st.sampling,
        load: st.load,
        think: st.think,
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
                if let Some(w) = writer.as_deref_mut() {
                    w.fail(Status::Cancelled, "abgebrochen");
                }
                return Ok(None);
            }
        };
        let Some(ev) = ev else {
            const ENDED: &str = "Antwortstrom endete ohne Abschluss";
            eprintln!("{}", ui::red(ENDED));
            if let Some(w) = writer.as_deref_mut() {
                w.fail(Status::Error, ENDED);
            }
            return Ok(None);
        };
        if let Some(w) = writer.as_deref_mut() {
            w.on_event(&ev);
        }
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
