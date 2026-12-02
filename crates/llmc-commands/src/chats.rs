//! Stored chats: one JSON file per chat in the app's data folder.
//!
//! The store is the truth. The question is saved before the request goes out,
//! the answer is saved while it streams, and an answer that was still streaming
//! when the process ended is marked [`MessageState::Interrupted`] at the next
//! start: the half answer stays visible and a crash never costs a chat.

use crate::{CmdError, Ctx, Effect, command, schema};
use llmc_core::{Metrics, Role};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageState {
    #[default]
    Complete,
    /// The answer is being written right now.
    Streaming,
    /// The process ended, or the user stopped, before the answer was complete.
    Interrupted,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredMessage {
    pub role: Role,
    pub text: String,
    /// Reasoning is shown and stored, but never sent back to the model.
    #[serde(default)]
    pub reasoning: String,
    #[serde(default)]
    pub metrics: Option<Metrics>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub state: MessageState,
}

impl StoredMessage {
    pub fn user(text: impl Into<String>) -> Self {
        StoredMessage { role: Role::User, text: text.into(), reasoning: String::new(), metrics: None, error: None, state: MessageState::Complete }
    }

    /// Whether the message belongs in the next prompt: complete, without error and not empty.
    pub fn in_prompt(&self) -> bool {
        self.state == MessageState::Complete && self.error.is_none() && !self.text.is_empty()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chat {
    pub id: String,
    pub title: String,
    /// The model as `backend/id`.
    pub model: String,
    /// Seconds since the Unix epoch.
    pub created: u64,
    pub updated: u64,
    pub messages: Vec<StoredMessage>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatSummary {
    pub id: String,
    pub title: String,
    pub model: String,
    pub updated: u64,
    pub messages: usize,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// A chat id names a file, so it is limited to lowercase letters, digits and `-`.
pub fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// The first line of the first question, shortened.
pub fn title_from(text: &str) -> String {
    let line = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim();
    let mut title: String = line.chars().take(60).collect();
    if line.chars().count() > 60 {
        title.push('…');
    }
    title
}

pub struct ChatStore {
    dir: PathBuf,
    /// One writer at a time, so two saves of one chat cannot interleave.
    write: Mutex<()>,
    counter: AtomicU32,
}

impl ChatStore {
    /// Opens the store and marks answers that were still streaming as interrupted.
    pub fn open(dir: impl Into<PathBuf>) -> Self {
        let store = ChatStore { dir: dir.into(), write: Mutex::new(()), counter: AtomicU32::new(0) };
        store.mark_interrupted();
        store
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The file a chat is stored in.
    pub fn file(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    fn mark_interrupted(&self) {
        for mut chat in self.read_all() {
            let mut changed = false;
            for m in &mut chat.messages {
                if m.state == MessageState::Streaming {
                    m.state = MessageState::Interrupted;
                    changed = true;
                }
            }
            if changed {
                // Best effort: a chat that cannot be rewritten is still readable.
                let _ = self.write(&chat);
            }
        }
    }

    fn read_all(&self) -> Vec<Chat> {
        let Ok(entries) = std::fs::read_dir(&self.dir) else { return Vec::new() };
        entries
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
            .filter_map(|e| std::fs::read(e.path()).ok())
            .filter_map(|bytes| serde_json::from_slice::<Chat>(&bytes).ok())
            .filter(|c| valid_id(&c.id))
            .collect()
    }

    /// All chats, the most recently changed first.
    pub fn list(&self) -> Vec<ChatSummary> {
        let mut all: Vec<ChatSummary> = self
            .read_all()
            .into_iter()
            .map(|c| ChatSummary { id: c.id, title: c.title, model: c.model, updated: c.updated, messages: c.messages.len() })
            .collect();
        all.sort_by(|a, b| b.updated.cmp(&a.updated).then_with(|| b.id.cmp(&a.id)));
        all
    }

    pub fn get(&self, id: &str) -> Result<Chat, String> {
        if !valid_id(id) {
            return Err(format!("invalid chat id {id:?}"));
        }
        let bytes = std::fs::read(self.file(id)).map_err(|_| format!("there is no chat {id:?}"))?;
        serde_json::from_slice(&bytes).map_err(|e| format!("chat {id:?} cannot be read: {e}"))
    }

    /// A new, empty chat. It is stored by the first [`save`](Self::save).
    pub fn new_chat(&self, model: &str) -> Chat {
        let millis = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        let t = now();
        Chat {
            id: format!("{millis:x}-{:04x}", n & 0xffff),
            title: String::new(),
            model: model.to_string(),
            created: t,
            updated: t,
            messages: Vec::new(),
        }
    }

    fn write(&self, chat: &Chat) -> Result<(), String> {
        if !valid_id(&chat.id) {
            return Err(format!("invalid chat id {:?}", chat.id));
        }
        let bytes = serde_json::to_vec_pretty(chat).map_err(|e| e.to_string())?;
        let _guard = self.write.lock().unwrap_or_else(PoisonError::into_inner);
        std::fs::create_dir_all(&self.dir).map_err(|e| format!("{}: {e}", self.dir.display()))?;
        craft_atomic::atomic_write(&self.file(&chat.id), &bytes).map_err(|e| format!("chat could not be saved: {e}"))
    }

    /// Saves the chat and sets its change time.
    pub fn save(&self, chat: &mut Chat) -> Result<(), String> {
        chat.updated = now();
        self.write(chat)
    }

    /// Deletes a chat. Returns whether there was one.
    pub fn delete(&self, id: &str) -> Result<bool, String> {
        if !valid_id(id) {
            return Err(format!("invalid chat id {id:?}"));
        }
        match std::fs::remove_file(self.file(id)) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(format!("chat could not be deleted: {e}")),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatsListArgs {}

pub async fn chats_list(ctx: &Ctx, _args: ChatsListArgs) -> Result<Vec<ChatSummary>, CmdError> {
    Ok(ctx.chats.list())
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatIdArgs {
    pub id: String,
}

pub async fn chats_get(ctx: &Ctx, args: ChatIdArgs) -> Result<Chat, CmdError> {
    ctx.chats.get(&args.id).map_err(CmdError::not_found)
}

#[derive(Debug, Clone, Serialize)]
pub struct Deleted {
    pub deleted: bool,
}

pub async fn chats_delete(ctx: &Ctx, args: ChatIdArgs) -> Result<Deleted, CmdError> {
    if !valid_id(&args.id) {
        return Err(CmdError::invalid(format!("invalid chat id {:?}", args.id)));
    }
    ctx.writable(&ctx.chats.file(&args.id))?;
    ctx.chats.delete(&args.id).map(|deleted| Deleted { deleted }).map_err(CmdError::failed)
}

command!(
    ListCmd,
    "chats.list",
    "Chats",
    "The stored chats, the most recently changed first.",
    Effect::Read,
    schema::object(json!({}), &[]),
    chats_list
);

command!(
    GetCmd,
    "chats.get",
    "Chat",
    "A stored chat with all its messages. Reasoning is stored apart from the answer; an interrupted answer keeps what was written.",
    Effect::Read,
    schema::object(json!({"id": schema::string("Chat id from chats.list")}), &["id"]),
    chats_get
);

command!(
    DeleteCmd,
    "chats.delete",
    "Delete chat",
    "Deletes a stored chat. This cannot be undone.",
    Effect::Files,
    schema::object(json!({"id": schema::string("Chat id from chats.list")}), &["id"]),
    chats_delete
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_streaming_answer_is_interrupted_after_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let store = ChatStore::open(dir.path());
        let mut chat = store.new_chat("llmcraft/test");
        chat.messages.push(StoredMessage::user("hello"));
        chat.messages.push(StoredMessage {
            role: Role::Assistant,
            text: "half an".into(),
            reasoning: String::new(),
            metrics: None,
            error: None,
            state: MessageState::Streaming,
        });
        store.save(&mut chat).unwrap();

        let reopened = ChatStore::open(dir.path());
        let back = reopened.get(&chat.id).unwrap();
        assert_eq!(back.messages[1].state, MessageState::Interrupted);
        assert_eq!(back.messages[1].text, "half an");
        assert!(!back.messages[1].in_prompt());
    }

    #[test]
    fn an_id_cannot_leave_the_folder() {
        let dir = tempfile::tempdir().unwrap();
        let store = ChatStore::open(dir.path());
        assert!(store.get("../secret").is_err());
        assert!(store.delete("a/b").is_err());
        assert!(!valid_id("A"));
    }
}
