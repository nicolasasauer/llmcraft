//! `chat.send`: one answer of a model to a history.
//!
//! Takes the whole history (`messages`), just a `prompt` (and `system`), or a
//! stored chat (`chat`) that the prompt continues. Events (phases, reasoning,
//! text, heartbeat) go to [`Ctx::progress`] as [`Progress::Chat`]; the result
//! holds the finished answer. Reasoning is kept apart and never goes into the
//! next prompt.

use crate::chats::{Chat, ChatStore, MessageState, StoredMessage, title_from};
use crate::{CmdError, Ctx, Effect, Progress, command, schema};
use futures_util::StreamExt;
use llmc_core::{ChatMessage, ChatRequest, Event, GpuMode, LoadOptions, Metrics, Role, Sampling};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::{Duration, Instant};

/// How often a streaming answer is written to the chat store.
const SAVE_EVERY: Duration = Duration::from_millis(300);

/// `chat` value that starts a new stored chat.
pub const NEW_CHAT: &str = "new";

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatArgs {
    /// `backend/id` or a name that is unique across backends.
    pub model: String,
    /// The history so far. Its last message must be the user's, unless `prompt` is set.
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    /// Appended as the last user message.
    #[serde(default)]
    pub prompt: Option<String>,
    /// Put first.
    #[serde(default)]
    pub system: Option<String>,
    /// A stored chat to continue (its id), or `new` to start one. Needs `prompt`; excludes `messages`.
    #[serde(default)]
    pub chat: Option<String>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
    /// Context length in tokens (takes effect when the model loads).
    #[serde(default)]
    pub context_length: Option<u32>,
    #[serde(default)]
    pub gpu: GpuMode,
    /// Ask for reasoning; left out, it is up to the model.
    #[serde(default)]
    pub think: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatResult {
    /// The resolved name, `backend/id`.
    pub model: String,
    pub answer: String,
    /// Reasoning, if the model gave any.
    pub reasoning: Option<String>,
    pub metrics: Metrics,
    /// The stored chat this answer belongs to, if one was asked for.
    pub chat: Option<String>,
}

fn build_messages(args: &ChatArgs, stored: Option<&Chat>) -> Result<Vec<ChatMessage>, CmdError> {
    let mut msgs = Vec::with_capacity(args.messages.len() + 2);
    if let Some(s) = &args.system {
        if args.messages.iter().any(|m| m.role == Role::System) {
            return Err(CmdError::invalid("system and a system message in messages exclude each other"));
        }
        msgs.push(ChatMessage::new(Role::System, s.clone()));
    }
    if let Some(chat) = stored {
        // Only complete answers belong in the next prompt, reasoning never.
        msgs.extend(chat.messages.iter().filter(|m| m.in_prompt()).map(|m| ChatMessage::new(m.role, m.text.clone())));
    }
    msgs.extend(args.messages.iter().cloned());
    if let Some(p) = &args.prompt {
        msgs.push(ChatMessage::new(Role::User, p.clone()));
    }
    match msgs.last() {
        Some(m) if m.role == Role::User => Ok(msgs),
        Some(_) => Err(CmdError::invalid("the last message must be the user's")),
        None => Err(CmdError::invalid("give prompt or messages")),
    }
}

fn check_args(args: &ChatArgs) -> Result<(), CmdError> {
    if let Some(t) = args.temperature
        && !(0.0..=2.0).contains(&t)
    {
        return Err(CmdError::invalid("temperature must be between 0 and 2"));
    }
    if let Some(p) = args.top_p
        && !(p > 0.0 && p <= 1.0)
    {
        return Err(CmdError::invalid("top_p must be greater than 0 and at most 1"));
    }
    if args.max_tokens == Some(0) {
        return Err(CmdError::invalid("max_tokens must be at least 1"));
    }
    if args.context_length.is_some_and(|c| !(256..=1_048_576).contains(&c)) {
        return Err(CmdError::invalid("context_length must be between 256 and 1048576"));
    }
    if args.chat.is_some() {
        if !args.messages.is_empty() {
            return Err(CmdError::invalid("chat and messages exclude each other: a stored chat brings its own history"));
        }
        if args.prompt.as_deref().is_none_or(|p| p.trim().is_empty()) {
            return Err(CmdError::invalid("chat needs a prompt"));
        }
    }
    Ok(())
}

/// The stored side of one answer. If the command ends before the answer does
/// (cancelled, or its future dropped), dropping this marks the answer interrupted.
struct Recording<'a> {
    store: &'a ChatStore,
    chat: Chat,
    last_save: Instant,
    finished: bool,
}

impl Recording<'_> {
    fn answer(&mut self) -> Option<&mut StoredMessage> {
        self.chat.messages.last_mut()
    }

    fn save(&mut self) -> Result<(), CmdError> {
        self.last_save = Instant::now();
        self.store.save(&mut self.chat).map_err(CmdError::failed)
    }

    /// Saves if the last save is long enough ago. A failed save while streaming is not worth losing the answer for.
    fn save_if_due(&mut self) {
        if self.last_save.elapsed() >= SAVE_EVERY {
            let _ = self.save();
        }
    }

    fn finish(&mut self, state: MessageState, metrics: Option<Metrics>, error: Option<String>) -> Result<(), CmdError> {
        if let Some(m) = self.answer() {
            m.state = state;
            m.metrics = metrics;
            m.error = error;
        }
        self.finished = true;
        self.save()
    }
}

impl Drop for Recording<'_> {
    fn drop(&mut self) {
        if !self.finished {
            if let Some(m) = self.answer() {
                m.state = MessageState::Interrupted;
            }
            let _ = self.store.save(&mut self.chat);
        }
    }
}

pub async fn chat(ctx: &Ctx, args: ChatArgs) -> Result<ChatResult, CmdError> {
    check_args(&args)?;
    let model = ctx.engine.resolve(&args.model).await.map_err(CmdError::not_found)?;

    let stored = match args.chat.as_deref() {
        None => None,
        Some(NEW_CHAT) => Some(ctx.chats.new_chat(&model.full_name())),
        Some(id) => Some(ctx.chats.get(id).map_err(CmdError::not_found)?),
    };
    let messages = build_messages(&args, stored.as_ref())?;

    // The question is stored before the request goes out.
    let mut recording = match stored {
        None => None,
        Some(mut chat) => {
            ctx.writable(&ctx.chats.file(&chat.id))?;
            let prompt = args.prompt.clone().unwrap_or_default();
            if chat.title.is_empty() {
                chat.title = title_from(&prompt);
            }
            chat.model = model.full_name();
            chat.messages.push(StoredMessage::user(prompt));
            chat.messages.push(StoredMessage {
                role: Role::Assistant,
                text: String::new(),
                reasoning: String::new(),
                metrics: None,
                error: None,
                state: MessageState::Streaming,
            });
            let mut r = Recording { store: &ctx.chats, chat, last_save: Instant::now(), finished: false };
            r.save()?;
            ctx.report(Progress::Stored { chat: r.chat.id.clone() });
            Some(r)
        }
    };
    let chat_id = recording.as_ref().map(|r| r.chat.id.clone());

    let req = ChatRequest {
        model: model.id.clone(),
        messages,
        sampling: Sampling { temperature: args.temperature, top_p: args.top_p, max_tokens: args.max_tokens, seed: args.seed, stop: Vec::new() },
        load: LoadOptions { context_length: args.context_length, gpu: args.gpu },
        think: args.think,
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
            let message = "the answer stream ended without a result";
            if let Some(r) = &mut recording {
                r.finish(MessageState::Interrupted, None, Some(message.into()))?;
            }
            return Err(CmdError::failed(message));
        };
        ctx.report(Progress::Chat { event: ev.clone() });
        match ev {
            Event::Delta { text } => {
                answer.push_str(&text);
                if let Some(r) = &mut recording {
                    if let Some(m) = r.answer() {
                        m.text.push_str(&text);
                    }
                    r.save_if_due();
                }
            }
            Event::Reasoning { text } => {
                reasoning.push_str(&text);
                if let Some(r) = &mut recording {
                    if let Some(m) = r.answer() {
                        m.reasoning.push_str(&text);
                    }
                    r.save_if_due();
                }
            }
            Event::Done { metrics } => {
                if let Some(r) = &mut recording {
                    r.finish(MessageState::Complete, Some(metrics.clone()), None)?;
                }
                return Ok(ChatResult {
                    model: model.full_name(),
                    answer,
                    reasoning: (!reasoning.is_empty()).then_some(reasoning),
                    metrics,
                    chat: chat_id,
                });
            }
            Event::Error { message } => {
                if let Some(r) = &mut recording {
                    r.finish(MessageState::Complete, None, Some(message.clone()))?;
                }
                return Err(CmdError::failed(message));
            }
            Event::Status { .. } | Event::Heartbeat => {}
        }
    }
}

command!(
    Cmd,
    "chat.send",
    "Chat",
    "Lets a local model answer. Pass a prompt (optionally with system), the whole history in messages, or chat to continue a stored chat (`new` starts one; the question is stored before the model runs). Loads the model if needed. Returns the answer, the reasoning apart from it, and measurements.",
    Effect::Load,
    schema::object(
        json!({
            "model": schema::string("backend/id or a unique name, see models.list"),
            "prompt": schema::string("The question; appended as the last user message"),
            "system": schema::string("System prompt"),
            "chat": schema::string("A stored chat's id to continue, or `new`; needs prompt, excludes messages"),
            "messages": {
                "type": "array",
                "description": "The history so far",
                "items": schema::object(json!({
                    "role": schema::one_of("Role", &["system", "user", "assistant"]),
                    "content": schema::string("Text"),
                }), &["role", "content"]),
            },
            "temperature": schema::number("Temperature", 0.0, 2.0),
            "top_p": schema::number("top-p", 0.0, 1.0),
            "max_tokens": schema::integer("Most tokens to generate", 1, 1_048_576),
            "seed": schema::integer("Seed", 0, u64::MAX),
            "context_length": schema::integer("Context length in tokens (takes effect when the model loads)", 256, 1_048_576),
            "gpu": schema::one_of("How much of the model goes to the GPU", &["auto", "max", "off"]),
            "think": schema::boolean("Turn reasoning on or off; left out, it is up to the model"),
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
        let a = ChatArgs { prompt: Some("Hello".into()), system: Some("short".into()), ..Default::default() };
        let m = build_messages(&a, None).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m[0].role, Role::System);
        assert_eq!(m[1].role, Role::User);
    }

    #[test]
    fn history_must_end_with_user() {
        let a = ChatArgs { messages: vec![ChatMessage::new(Role::Assistant, "x")], ..Default::default() };
        assert!(build_messages(&a, None).is_err());
        assert!(build_messages(&ChatArgs::default(), None).is_err());
    }

    #[test]
    fn out_of_range_sampling_is_rejected() {
        let a = ChatArgs { temperature: Some(5.0), ..Default::default() };
        assert!(check_args(&a).is_err());
    }

    #[test]
    fn a_stored_chat_leaves_failed_and_interrupted_answers_out_of_the_prompt() {
        let failed = StoredMessage {
            role: Role::Assistant,
            text: "half".into(),
            reasoning: "thought".into(),
            metrics: None,
            error: None,
            state: MessageState::Interrupted,
        };
        let chat = Chat {
            id: "a".into(),
            title: String::new(),
            model: "m".into(),
            created: 0,
            updated: 0,
            messages: vec![StoredMessage::user("one"), failed],
        };
        let a = ChatArgs { prompt: Some("two".into()), chat: Some("a".into()), ..Default::default() };
        let m = build_messages(&a, Some(&chat)).unwrap();
        let texts: Vec<&str> = m.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(texts, ["one", "two"]);
    }
}
