//! `chat.send`: eine Antwort eines Modells auf einen Verlauf.
//!
//! Nimmt den ganzen Verlauf (`messages`) oder bequem nur `prompt` (und
//! `system`). Ereignisse (Phasen, Denkschritte, Text, Herzschlag) gehen als
//! [`Progress::Chat`] an [`Ctx::progress`]; das Ergebnis enthält die fertige
//! Antwort. Denkschritte stehen getrennt und gehören nicht in den nächsten Prompt.

use crate::{command, schema, CmdError, Ctx, Effect, Progress};
use futures_util::StreamExt;
use llmc_core::{ChatMessage, ChatRequest, Event, GpuMode, LoadOptions, Metrics, Role, Sampling};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatArgs {
    /// `backend/id` oder ein eindeutiger Name.
    pub model: String,
    /// Bisheriger Verlauf. Die letzte Nachricht muss vom Nutzer sein, außer `prompt` ist gesetzt.
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    /// Wird als letzte Nutzernachricht angehängt.
    #[serde(default)]
    pub prompt: Option<String>,
    /// Wird als erste Nachricht vorangestellt.
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    /// 0 = aus.
    #[serde(default)]
    pub top_k: Option<u32>,
    /// 0 = aus.
    #[serde(default)]
    pub min_p: Option<f32>,
    /// 1 = aus.
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    /// Fenster der Wiederholungsstrafe in Tokens.
    #[serde(default)]
    pub repeat_last_n: Option<u32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
    /// Kontextlänge in Tokens (wirkt beim Laden).
    #[serde(default)]
    pub context_length: Option<u32>,
    #[serde(default)]
    pub gpu: GpuMode,
    /// Haltedauer des Modells in Sekunden nach dieser Antwort.
    #[serde(default)]
    pub keep_alive: Option<u32>,
    /// Denkschritte anfordern; ohne Angabe je nach Modell.
    #[serde(default)]
    pub think: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatResult {
    /// Aufgelöster Name, `backend/id`.
    pub model: String,
    pub answer: String,
    /// Denkschritte, falls das Modell welche geliefert hat.
    pub reasoning: Option<String>,
    pub metrics: Metrics,
}

fn build_messages(args: &ChatArgs) -> Result<Vec<ChatMessage>, CmdError> {
    let mut msgs = Vec::with_capacity(args.messages.len() + 2);
    if let Some(s) = &args.system {
        if args.messages.iter().any(|m| m.role == Role::System) {
            return Err(CmdError::invalid("system und eine System-Nachricht in messages schließen sich aus"));
        }
        msgs.push(ChatMessage::new(Role::System, s.clone()));
    }
    msgs.extend(args.messages.iter().cloned());
    if let Some(p) = &args.prompt {
        msgs.push(ChatMessage::new(Role::User, p.clone()));
    }
    match msgs.last() {
        Some(m) if m.role == Role::User => Ok(msgs),
        Some(_) => Err(CmdError::invalid("die letzte Nachricht muss vom Nutzer (user) sein")),
        None => Err(CmdError::invalid("prompt oder messages angeben")),
    }
}

fn check_sampling(args: &ChatArgs) -> Result<(), CmdError> {
    if let Some(t) = args.temperature {
        if !(0.0..=2.0).contains(&t) {
            return Err(CmdError::invalid("temperature muss zwischen 0 und 2 liegen"));
        }
    }
    if let Some(p) = args.top_p {
        if !(p > 0.0 && p <= 1.0) {
            return Err(CmdError::invalid("top_p muss größer als 0 und höchstens 1 sein"));
        }
    }
    if args.max_tokens == Some(0) {
        return Err(CmdError::invalid("max_tokens muss mindestens 1 sein"));
    }
    sampling(args).validate().map_err(CmdError::invalid)?;
    load_options(args).check().map_err(CmdError::invalid)
}

fn load_options(args: &ChatArgs) -> LoadOptions {
    LoadOptions { context_length: args.context_length, gpu: args.gpu, keep_alive: args.keep_alive }
}

fn sampling(args: &ChatArgs) -> Sampling {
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

pub async fn chat(ctx: &Ctx, args: ChatArgs) -> Result<ChatResult, CmdError> {
    let messages = build_messages(&args)?;
    check_sampling(&args)?;
    let model = ctx.engine.resolve(&args.model).await.map_err(CmdError::not_found)?;
    let req = ChatRequest {
        model: model.id.clone(),
        messages,
        sampling: sampling(&args),
        load: load_options(&args),
        think: args.think,
        // Tools über chat.send kommen mit der Agent-Schleife (llmc-agent).
        tools: Vec::new(),
    };
    let stream = ctx.engine.chat(&model, req);
    tokio::pin!(stream);
    let mut answer = String::new();
    let mut reasoning = String::new();
    loop {
        let ev = tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => return Err(CmdError::cancelled()),
            ev = stream.next() => ev,
        };
        let Some(ev) = ev else {
            return Err(CmdError::failed("Antwortstrom endete ohne Abschluss"));
        };
        ctx.report(Progress::Chat { event: ev.clone() });
        match ev {
            Event::Delta { text } => answer.push_str(&text),
            Event::Reasoning { text } => reasoning.push_str(&text),
            Event::Done { metrics } => {
                return Ok(ChatResult {
                    model: model.full_name(),
                    answer,
                    reasoning: (!reasoning.is_empty()).then_some(reasoning),
                    metrics,
                })
            }
            Event::Error { message } => return Err(CmdError::failed(message)),
            // Ohne Tools in der Anfrage ruft kein Backend welche auf.
            Event::Status { .. } | Event::Heartbeat | Event::ToolCall { .. } | Event::ToolResult { .. } | Event::ApprovalNeeded { .. } => {}
        }
    }
}

command!(
    Cmd,
    "chat.send",
    "Chatten",
    "Lässt ein lokales Modell antworten. Entweder prompt (optional mit system) oder den ganzen Verlauf in messages übergeben. Lädt das Modell bei Bedarf. Gibt Antwort, getrennte Denkschritte und Messwerte zurück.",
    Effect::Load,
    schema::object(
        json!({
            "model": schema::string("backend/id oder eindeutiger Name, siehe models.list"),
            "prompt": schema::string("Frage; wird als letzte Nutzernachricht angehängt"),
            "system": schema::string("System-Prompt"),
            "messages": {
                "type": "array",
                "description": "Bisheriger Verlauf",
                "items": schema::object(json!({
                    "role": schema::one_of("Rolle", &["system", "user", "assistant"]),
                    "content": schema::string("Text"),
                }), &["role", "content"]),
            },
            "temperature": schema::number("Temperatur", 0.0, 2.0),
            "top_p": schema::number("top-p", 0.0, 1.0),
            "top_k": schema::integer("top-k: nur die k wahrscheinlichsten Tokens; 0 = aus", 0, u32::MAX as u64),
            "min_p": schema::number("min-p: Mindestanteil an der höchsten Wahrscheinlichkeit; 0 = aus", 0.0, 1.0),
            "repeat_penalty": schema::number("Wiederholungsstrafe; 1 = aus, größer als 0", 0.0, 10.0),
            "repeat_last_n": schema::integer("Fenster der Wiederholungsstrafe in Tokens; 0 = aus", 0, u32::MAX as u64),
            "max_tokens": schema::integer("Höchstzahl erzeugter Tokens", 1, 1_048_576),
            "seed": schema::integer("Seed", 0, u64::MAX),
            "context_length": schema::integer("Kontextlänge in Tokens (wirkt beim Laden)", 256, 1_048_576),
            "gpu": schema::one_of("GPU-Anteil", &["auto", "max", "off"]),
            "keep_alive": schema::integer("Haltedauer des Modells in Sekunden nach der Antwort (0 = gleich entladen)", 0, llmc_core::MAX_KEEP_ALIVE_SECS as u64),
            "think": schema::boolean("Denkschritte an- oder abschalten; ohne Angabe je nach Modell"),
        }),
        &["model"]
    ),
    chat
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_and_system_build_a_history() {
        let a = ChatArgs { prompt: Some("Hallo".into()), system: Some("kurz".into()), ..Default::default() };
        let m = build_messages(&a).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m[0].role, Role::System);
        assert_eq!(m[1].role, Role::User);
    }

    #[test]
    fn history_must_end_with_user() {
        let a = ChatArgs { messages: vec![ChatMessage::new(Role::Assistant, "x")], ..Default::default() };
        assert!(build_messages(&a).is_err());
        assert!(build_messages(&ChatArgs::default()).is_err());
    }

    #[test]
    fn out_of_range_sampling_is_rejected() {
        let a = ChatArgs { temperature: Some(5.0), ..Default::default() };
        assert!(check_sampling(&a).is_err());
    }

    #[test]
    fn new_sampling_args_pass_through_and_are_checked() {
        let a: ChatArgs = serde_json::from_value(json!({"model": "m", "top_k": 20, "min_p": 0.05, "repeat_penalty": 1.1, "repeat_last_n": 64})).unwrap();
        assert!(check_sampling(&a).is_ok());
        let s = sampling(&a);
        assert_eq!((s.top_k, s.min_p, s.repeat_penalty, s.repeat_last_n), (Some(20), Some(0.05), Some(1.1), Some(64)));
        for bad in [ChatArgs { min_p: Some(1.5), ..Default::default() }, ChatArgs { repeat_penalty: Some(0.0), ..Default::default() }] {
            assert!(check_sampling(&bad).is_err());
        }
    }
}
