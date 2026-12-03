//! Chatverläufe in SQLite: Die Datenbank ist die Wahrheit (KONZEPT 7.6 Nr. 2).
//!
//! - Die Frage wird gespeichert, *bevor* die Anfrage rausgeht
//!   ([`Store::add_user_message`], dann [`Store::begin_answer`]).
//! - Die Antwort wird während des Streams laufend fortgeschrieben
//!   ([`AnswerWriter`], höchstens alle 300 ms ein Schreibvorgang). Text und
//!   Denkschritte liegen in getrennten Spalten, die Messwerte kommen am Ende.
//! - Beim Start werden hängengebliebene Antworten als `interrupted` markiert
//!   ([`Store::recover_interrupted`]); der halbe Text bleibt erhalten.
//! - Ein Fehler wird mit Grund gespeichert.
//!
//! Jede Nachricht kennt ihre Eltern-Nachricht (`parent_id`). Der Verlauf eines
//! Chats ist der Pfad von der jüngsten Nachricht zurück zur Wurzel. Damit
//! lassen sich verzweigte Verläufe später ergänzen, ohne das Schema zu ändern.

mod writer;

pub use writer::AnswerWriter;

use llmc_core::{ChatMessage, ChatRequest, LoadOptions, Metrics, Role, Sampling, ToolCall};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub type ChatId = i64;
pub type MessageId = i64;

/// Eine Antwort im Zustand `streaming`, die so lange nicht mehr
/// fortgeschrieben wurde, gilt als hängengeblieben. Der Schreiber meldet sich
/// mindestens bei jedem `Heartbeat` (alle 10 s Stille), ein laufender Stream
/// eines anderen Prozesses (App und CLI gleichzeitig) bleibt so unberührt.
pub const STALE_AFTER: Duration = Duration::from_secs(30);

/// Höchstens so lang wird ein Chattitel aus der ersten Frage.
const TITLE_CHARS: usize = 60;

#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    #[error("Chat-Datenbank: {0}")]
    Sql(#[from] rusqlite::Error),
    #[error("Chat-Datenbank: JSON-Spalte (Messwerte, Tool-Aufrufe, Einstellungen) nicht lesbar: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Chat-Datenbank: Ordner {path} nicht anlegbar: {source}")]
    Dir { path: PathBuf, source: std::io::Error },
    #[error("Chat {0} gibt es nicht")]
    NoChat(ChatId),
    #[error("Nachricht {0} gibt es nicht")]
    NoMessage(MessageId),
    #[error("Chat-Datenbank: unbekannter Wert {0:?} in Spalte {1}")]
    BadValue(String, &'static str),
    #[error("Chat-Datenbank stammt von einer neueren LLM-Craft-Version (Schema {found}, diese kennt {known}); bitte LLM Craft aktualisieren")]
    NewerSchema { found: i64, known: i64 },
}

pub type Result<T> = std::result::Result<T, StoreError>;

/// Zustand einer gespeicherten Nachricht.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// Fertig (Fragen sind immer fertig).
    Complete,
    /// Die Antwort läuft und wird fortgeschrieben.
    Streaming,
    /// Der Prozess endete, bevor die Antwort fertig war. Der halbe Text bleibt.
    Interrupted,
    /// Vom Nutzer abgebrochen.
    Cancelled,
    /// Fehler; der Grund steht in `error`.
    Error,
}

impl Status {
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Complete => "complete",
            Status::Streaming => "streaming",
            Status::Interrupted => "interrupted",
            Status::Cancelled => "cancelled",
            Status::Error => "error",
        }
    }

    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "complete" => Status::Complete,
            "streaming" => Status::Streaming,
            "interrupted" => Status::Interrupted,
            "cancelled" => Status::Cancelled,
            "error" => Status::Error,
            other => return Err(StoreError::BadValue(other.into(), "status")),
        })
    }

    /// Kurz und deutsch für Oberflächen.
    pub fn label(self) -> &'static str {
        match self {
            Status::Complete => "fertig",
            Status::Streaming => "läuft",
            Status::Interrupted => "unterbrochen",
            Status::Cancelled => "abgebrochen",
            Status::Error => "Fehler",
        }
    }
}

fn parse_role(s: &str) -> Result<Role> {
    Ok(match s {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => return Err(StoreError::BadValue(other.into(), "role")),
    })
}

/// Die Einstellungen, mit denen eine Antwort angefragt wurde: Sampling
/// (auch `top_k`, `min_p`, Wiederholungsstrafe), Ladeoptionen (auch
/// `keep_alive`) und Denkschritte. Gespeichert als JSON je Antwort, damit sie
/// verlustfrei zurückkommen, auch wenn später Felder dazukommen.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RequestSettings {
    pub sampling: Sampling,
    pub load: LoadOptions,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think: Option<bool>,
}

impl RequestSettings {
    pub fn of(req: &ChatRequest) -> Self {
        RequestSettings { sampling: req.sampling.clone(), load: req.load.clone(), think: req.think }
    }
}

/// Ein Chat für Listen.
#[derive(Debug, Clone, Serialize)]
pub struct ChatSummary {
    pub id: ChatId,
    pub title: String,
    /// Modell als `backend/id`.
    pub model: String,
    pub created_at: i64,
    pub updated_at: i64,
    pub messages: u64,
}

/// Kopf eines Chats.
#[derive(Debug, Clone, Serialize)]
pub struct Chat {
    pub id: ChatId,
    pub title: String,
    pub model: String,
    pub system_prompt: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct StoredMessage {
    pub id: MessageId,
    pub chat_id: ChatId,
    /// Vorgänger im Verlauf; `None` bei der ersten Nachricht.
    pub parent_id: Option<MessageId>,
    pub role: Role,
    pub content: String,
    /// Denkschritte, getrennt vom Text. Gehören nie in den nächsten Prompt.
    pub reasoning: String,
    pub status: Status,
    /// Grund bei `Error`, `Cancelled` und `Interrupted`.
    pub error: Option<String>,
    /// Messwerte, sobald die Antwort fertig ist.
    pub metrics: Option<Metrics>,
    /// Modell, das die Antwort geschrieben hat.
    pub model: Option<String>,
    /// Nur bei Antworten: Tools, die das Modell aufgerufen hat.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Nur bei `Role::Tool`: auf welchen Aufruf das Ergebnis antwortet.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Nur bei Antworten: womit sie angefragt wurde.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub settings: Option<RequestSettings>,
    pub created_at: i64,
    pub updated_at: i64,
}

/// Millisekunden seit 1970.
pub fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0)
}

fn title_from(text: &str) -> String {
    let line = text.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("");
    let mut t: String = line.chars().take(TITLE_CHARS).collect();
    if line.chars().count() > TITLE_CHARS {
        t.push('…');
    }
    t
}

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS chats (
    id            INTEGER PRIMARY KEY,
    title         TEXT    NOT NULL DEFAULT '',
    model         TEXT    NOT NULL,
    system_prompt TEXT,
    created_at    INTEGER NOT NULL,
    updated_at    INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY,
    chat_id    INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    parent_id  INTEGER REFERENCES messages(id) ON DELETE CASCADE,
    role       TEXT    NOT NULL,
    content    TEXT    NOT NULL DEFAULT '',
    reasoning  TEXT    NOT NULL DEFAULT '',
    status     TEXT    NOT NULL,
    error      TEXT,
    metrics    TEXT,
    model      TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_chat ON messages(chat_id, id);
CREATE INDEX IF NOT EXISTS messages_parent ON messages(parent_id);
CREATE INDEX IF NOT EXISTS messages_status ON messages(status);
";

/// Stand des Schemas in `PRAGMA user_version`.
///
/// - 1: Chats und Nachrichten mit `parent_id`.
/// - 2: `tool_calls` (JSON), `tool_call_id` und `settings` (JSON) je Nachricht.
pub const SCHEMA_VERSION: i64 = 2;

/// Schritte von Version `n - 1` auf `n`, der Reihe nach. Die Tabellen von
/// Version 1 legt [`SCHEMA`] an; jede spätere Änderung kommt hier dazu und
/// wird nie nachträglich geändert.
const MIGRATIONS: [(i64, &str); 1] = [(
    2,
    "ALTER TABLE messages ADD COLUMN tool_calls TEXT;
     ALTER TABLE messages ADD COLUMN tool_call_id TEXT;
     ALTER TABLE messages ADD COLUMN settings TEXT;",
)];

/// Die Chat-Datenbank. Eine Verbindung hinter einem Mutex, damit Oberfläche
/// und Hintergrundaufgaben sie teilen können (`Arc<Store>`).
pub struct Store {
    conn: Mutex<Connection>,
}

impl Store {
    /// `<home>/chats.sqlite3` (siehe `llmc_core::paths::home`).
    pub fn default_path() -> PathBuf {
        llmc_core::paths::home().join("chats.sqlite3")
    }

    /// Öffnet die Datenbank am Standardort.
    pub fn open_default() -> Result<Self> {
        Self::open(&Self::default_path())
    }

    pub fn open(path: &Path) -> Result<Self> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|source| StoreError::Dir { path: dir.to_path_buf(), source })?;
        }
        let conn = Connection::open(path)?;
        // WAL: App und CLI dürfen gleichzeitig lesen und schreiben.
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        Self::init(conn)
    }

    /// Nur im Speicher, z. B. für Tests oder wenn die Datei nicht zu öffnen ist.
    pub fn open_in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(mut conn: Connection) -> Result<Self> {
        conn.busy_timeout(Duration::from_secs(5))?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        let tx = conn.transaction()?;
        let v: i64 = tx.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if v > SCHEMA_VERSION {
            // Eine neuere Version hat die Datei angelegt; Felder, die diese
            // Version nicht kennt, gingen beim Schreiben verloren.
            return Err(StoreError::NewerSchema { found: v, known: SCHEMA_VERSION });
        }
        tx.execute_batch(SCHEMA)?;
        // Neue Datei: Version 0, Tabellen eben als Version 1 angelegt.
        let mut at = v.max(1);
        for (to, sql) in MIGRATIONS {
            if at < to {
                tx.execute_batch(sql)?;
                at = to;
            }
        }
        if v != at {
            tx.pragma_update(None, "user_version", at)?;
        }
        tx.commit()?;
        Ok(Store { conn: Mutex::new(conn) })
    }

    /// Stand des Schemas der geöffneten Datei.
    pub fn schema_version(&self) -> Result<i64> {
        Ok(self.conn().pragma_query_value(None, "user_version", |r| r.get(0))?)
    }

    fn conn(&self) -> MutexGuard<'_, Connection> {
        self.conn.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Markiert hängengebliebene Antworten als `interrupted`: alle im Zustand
    /// `streaming`, die seit [`STALE_AFTER`] nicht fortgeschrieben wurden.
    /// Beim Start aufrufen. Liefert die Zahl der markierten Antworten.
    pub fn recover_interrupted(&self) -> Result<usize> {
        self.recover_interrupted_older_than(STALE_AFTER)
    }

    pub fn recover_interrupted_older_than(&self, age: Duration) -> Result<usize> {
        let cutoff = now_ms() - age.as_millis() as i64;
        let n = self.conn().execute(
            "UPDATE messages SET status = 'interrupted',
                 error = COALESCE(error, 'Antwort wurde nicht fertig (Programm beendet oder abgestürzt)')
             WHERE status = 'streaming' AND updated_at <= ?1",
            params![cutoff],
        )?;
        Ok(n)
    }

    // ---- Chats ----

    /// Legt einen leeren Chat an. Der Titel kommt aus der ersten Frage.
    pub fn create_chat(&self, model: &str, system_prompt: Option<&str>) -> Result<ChatId> {
        let now = now_ms();
        let c = self.conn();
        c.execute(
            "INSERT INTO chats (title, model, system_prompt, created_at, updated_at) VALUES ('', ?1, ?2, ?3, ?3)",
            params![model, system_prompt.filter(|s| !s.trim().is_empty()), now],
        )?;
        Ok(c.last_insert_rowid())
    }

    pub fn chat(&self, id: ChatId) -> Result<Option<Chat>> {
        Ok(self
            .conn()
            .query_row(
                "SELECT id, title, model, system_prompt, created_at, updated_at FROM chats WHERE id = ?1",
                params![id],
                |r| {
                    Ok(Chat {
                        id: r.get(0)?,
                        title: r.get(1)?,
                        model: r.get(2)?,
                        system_prompt: r.get(3)?,
                        created_at: r.get(4)?,
                        updated_at: r.get(5)?,
                    })
                },
            )
            .optional()?)
    }

    /// Alle Chats, zuletzt benutzte zuerst.
    pub fn list_chats(&self) -> Result<Vec<ChatSummary>> {
        let c = self.conn();
        let mut st = c.prepare(
            "SELECT c.id, c.title, c.model, c.created_at, c.updated_at,
                    (SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id)
             FROM chats c ORDER BY c.updated_at DESC, c.id DESC",
        )?;
        let rows = st.query_map([], |r| {
            Ok(ChatSummary {
                id: r.get(0)?,
                title: r.get(1)?,
                model: r.get(2)?,
                created_at: r.get(3)?,
                updated_at: r.get(4)?,
                messages: r.get::<_, i64>(5)? as u64,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Löscht einen Chat samt Nachrichten. `false`, wenn es ihn nicht gab.
    pub fn delete_chat(&self, id: ChatId) -> Result<bool> {
        Ok(self.conn().execute("DELETE FROM chats WHERE id = ?1", params![id])? > 0)
    }

    pub fn set_system_prompt(&self, id: ChatId, system_prompt: Option<&str>) -> Result<()> {
        self.update_chat(id, "system_prompt", system_prompt.filter(|s| !s.trim().is_empty()))
    }

    /// Modell, mit dem der Chat weitergeht.
    pub fn set_model(&self, id: ChatId, model: &str) -> Result<()> {
        self.update_chat(id, "model", Some(model))
    }

    fn update_chat(&self, id: ChatId, column: &'static str, value: Option<&str>) -> Result<()> {
        let sql = format!("UPDATE chats SET {column} = ?1 WHERE id = ?2");
        match self.conn().execute(&sql, params![value, id])? {
            0 => Err(StoreError::NoChat(id)),
            _ => Ok(()),
        }
    }

    // ---- Nachrichten ----

    /// Jüngste Nachricht des Chats: das Ende des aktuellen Verlaufs.
    pub fn head(&self, chat: ChatId) -> Result<Option<MessageId>> {
        Ok(self
            .conn()
            .query_row("SELECT MAX(id) FROM messages WHERE chat_id = ?1", params![chat], |r| r.get(0))?)
    }

    /// Speichert eine Frage am Ende des Verlaufs. Vor dem Senden aufrufen.
    pub fn add_user_message(&self, chat: ChatId, text: &str) -> Result<MessageId> {
        let parent = self.head(chat)?;
        let now = now_ms();
        let mut c = self.conn();
        let tx = c.transaction()?;
        let title: Option<String> =
            tx.query_row("SELECT title FROM chats WHERE id = ?1", params![chat], |r| r.get(0)).optional()?;
        let Some(title) = title else { return Err(StoreError::NoChat(chat)) };
        tx.execute(
            "INSERT INTO messages (chat_id, parent_id, role, content, status, created_at, updated_at)
             VALUES (?1, ?2, 'user', ?3, 'complete', ?4, ?4)",
            params![chat, parent, text, now],
        )?;
        let id = tx.last_insert_rowid();
        if title.is_empty() {
            tx.execute("UPDATE chats SET title = ?1 WHERE id = ?2", params![title_from(text), chat])?;
        }
        tx.execute("UPDATE chats SET updated_at = ?1 WHERE id = ?2", params![now, chat])?;
        tx.commit()?;
        Ok(id)
    }

    /// Legt die (noch leere) Antwort auf `parent` im Zustand `streaming` an,
    /// mit den Einstellungen, mit denen sie angefragt wird.
    pub fn begin_answer(&self, chat: ChatId, parent: MessageId, model: &str, settings: &RequestSettings) -> Result<MessageId> {
        let now = now_ms();
        let settings = serde_json::to_string(settings)?;
        let c = self.conn();
        c.execute(
            "INSERT INTO messages (chat_id, parent_id, role, status, model, settings, created_at, updated_at)
             VALUES (?1, ?2, 'assistant', 'streaming', ?3, ?4, ?5, ?5)",
            params![chat, parent, model, settings, now],
        )?;
        let id = c.last_insert_rowid();
        c.execute("UPDATE chats SET updated_at = ?1 WHERE id = ?2", params![now, chat])?;
        Ok(id)
    }

    /// Schreibt den bisherigen Stand einer laufenden Antwort fort. Setzt den
    /// Zustand zurück auf `streaming`, falls ein anderer Prozess die Antwort
    /// zu früh für hängengeblieben hielt.
    pub fn update_answer(&self, id: MessageId, content: &str, reasoning: &str, tool_calls: &[ToolCall]) -> Result<()> {
        let calls = calls_json(tool_calls)?;
        let n = self.conn().execute(
            "UPDATE messages SET content = ?1, reasoning = ?2, tool_calls = ?3, status = 'streaming', error = NULL,
                 updated_at = ?4
             WHERE id = ?5",
            params![content, reasoning, calls, now_ms(), id],
        )?;
        if n == 0 {
            return Err(StoreError::NoMessage(id));
        }
        Ok(())
    }

    /// Schließt eine Antwort erfolgreich ab, mit Messwerten.
    pub fn finish_answer(&self, id: MessageId, a: &AnswerState<'_>, metrics: &Metrics) -> Result<()> {
        let m = serde_json::to_string(metrics)?;
        self.close_answer(id, a, Status::Complete, None, Some(&m))
    }

    /// Schließt eine Antwort mit Fehler, Abbruch oder Unterbrechung ab. Der
    /// bisherige Text bleibt, der Grund steht daneben.
    pub fn fail_answer(&self, id: MessageId, a: &AnswerState<'_>, status: Status, reason: &str) -> Result<()> {
        self.close_answer(id, a, status, Some(reason), None)
    }

    fn close_answer(
        &self,
        id: MessageId,
        a: &AnswerState<'_>,
        status: Status,
        error: Option<&str>,
        metrics: Option<&str>,
    ) -> Result<()> {
        let now = now_ms();
        let calls = calls_json(a.tool_calls)?;
        let c = self.conn();
        let n = c.execute(
            "UPDATE messages SET content = ?1, reasoning = ?2, tool_calls = ?3, status = ?4, error = ?5, metrics = ?6,
                 updated_at = ?7
             WHERE id = ?8",
            params![a.content, a.reasoning, calls, status.as_str(), error, metrics, now, id],
        )?;
        if n == 0 {
            return Err(StoreError::NoMessage(id));
        }
        c.execute(
            "UPDATE chats SET updated_at = ?1 WHERE id = (SELECT chat_id FROM messages WHERE id = ?2)",
            params![now, id],
        )?;
        Ok(())
    }

    /// Speichert das Ergebnis eines Tool-Aufrufs am Ende des Verlaufs (für
    /// eine Agent-Schleife). `is_error`: das Tool ist gescheitert, `content`
    /// nennt den Grund; gespeichert als Zustand `error`.
    pub fn add_tool_result(&self, chat: ChatId, call_id: &str, content: &str, is_error: bool) -> Result<MessageId> {
        let parent = self.head(chat)?;
        let now = now_ms();
        let status = if is_error { Status::Error } else { Status::Complete };
        let c = self.conn();
        if c.query_row("SELECT 1 FROM chats WHERE id = ?1", params![chat], |_| Ok(())).optional()?.is_none() {
            return Err(StoreError::NoChat(chat));
        }
        c.execute(
            "INSERT INTO messages (chat_id, parent_id, role, content, status, tool_call_id, created_at, updated_at)
             VALUES (?1, ?2, 'tool', ?3, ?4, ?5, ?6, ?6)",
            params![chat, parent, content, status.as_str(), call_id, now],
        )?;
        let id = c.last_insert_rowid();
        c.execute("UPDATE chats SET updated_at = ?1 WHERE id = ?2", params![now, chat])?;
        Ok(id)
    }

    /// Löscht eine Nachricht und alles, was darauf folgt (z. B. eine
    /// unterbrochene Antwort vor dem Neugenerieren).
    pub fn delete_message(&self, id: MessageId) -> Result<bool> {
        Ok(self.conn().execute("DELETE FROM messages WHERE id = ?1", params![id])? > 0)
    }

    pub fn message(&self, id: MessageId) -> Result<Option<StoredMessage>> {
        let c = self.conn();
        let mut st = c.prepare(&format!("{SELECT_MESSAGE} WHERE id = ?1"))?;
        let row = st.query_row(params![id], raw_message).optional()?;
        row.map(RawMessage::finish).transpose()
    }

    /// Der Verlauf eines Chats: Pfad von der jüngsten Nachricht zurück zur
    /// Wurzel, in Lesereihenfolge.
    pub fn messages(&self, chat: ChatId) -> Result<Vec<StoredMessage>> {
        let all: Vec<RawMessage> = {
            let c = self.conn();
            let mut st = c.prepare(&format!("{SELECT_MESSAGE} WHERE chat_id = ?1 ORDER BY id"))?;
            let rows = st.query_map(params![chat], raw_message)?;
            rows.collect::<rusqlite::Result<_>>()?
        };
        let by_id: std::collections::HashMap<MessageId, usize> = all.iter().enumerate().map(|(i, m)| (m.id, i)).collect();
        let mut path = Vec::new();
        let mut cur = all.last().map(|m| m.id);
        while let Some(id) = cur {
            let Some(&i) = by_id.get(&id) else { break };
            path.push(i);
            cur = all[i].parent_id;
        }
        path.reverse();
        let mut slots: Vec<Option<RawMessage>> = all.into_iter().map(Some).collect();
        path.into_iter().map(|i| slots[i].take().expect("Pfad ohne Doppel").finish()).collect()
    }

    /// Die Nachrichten für den nächsten Prompt: System-Prompt, Fragen, fertige
    /// Antworten (mit ihren Tool-Aufrufen) und Tool-Ergebnisse. Denkschritte
    /// nie; eine Frage, deren Antwort scheiterte, auch nicht.
    pub fn prompt_history(&self, chat: ChatId) -> Result<Vec<ChatMessage>> {
        let head = self.chat(chat)?.ok_or(StoreError::NoChat(chat))?;
        let msgs = self.messages(chat)?;
        let mut out = Vec::new();
        if let Some(s) = head.system_prompt {
            out.push(ChatMessage::new(Role::System, s));
        }
        for (i, m) in msgs.iter().enumerate() {
            match m.role {
                Role::User => {
                    // Gescheitert: Fehler, Abbruch oder Unterbrechung. Eine Antwort,
                    // die gerade läuft, ist die auf diese Frage.
                    let failed = msgs.get(i + 1).is_some_and(|n| {
                        n.role == Role::Assistant && !matches!(n.status, Status::Complete | Status::Streaming)
                    });
                    if !failed {
                        out.push(ChatMessage::new(Role::User, m.content.clone()));
                    }
                }
                Role::Assistant if m.status == Status::Complete => {
                    out.push(ChatMessage::assistant_calls(m.content.clone(), m.tool_calls.clone()))
                }
                Role::Assistant => {}
                Role::System => out.push(ChatMessage::new(Role::System, m.content.clone())),
                // Auch ein gescheitertes Tool geht zurück: Der Inhalt nennt dem Modell den Grund.
                Role::Tool => out.push(ChatMessage::tool_result(m.tool_call_id.clone().unwrap_or_default(), m.content.clone())),
            }
        }
        Ok(out)
    }
}

/// Der Stand einer Antwort, wie er geschrieben wird.
#[derive(Debug, Clone, Copy, Default)]
pub struct AnswerState<'a> {
    pub content: &'a str,
    pub reasoning: &'a str,
    pub tool_calls: &'a [ToolCall],
}

fn calls_json(calls: &[ToolCall]) -> Result<Option<String>> {
    Ok(if calls.is_empty() { None } else { Some(serde_json::to_string(calls)?) })
}

const SELECT_MESSAGE: &str = "SELECT id, chat_id, parent_id, role, content, reasoning, status, error, metrics, model, created_at, updated_at, tool_calls, tool_call_id, settings FROM messages";

struct RawMessage {
    id: MessageId,
    chat_id: ChatId,
    parent_id: Option<MessageId>,
    role: String,
    content: String,
    reasoning: String,
    status: String,
    error: Option<String>,
    metrics: Option<String>,
    model: Option<String>,
    created_at: i64,
    updated_at: i64,
    tool_calls: Option<String>,
    tool_call_id: Option<String>,
    settings: Option<String>,
}

fn raw_message(r: &rusqlite::Row<'_>) -> rusqlite::Result<RawMessage> {
    Ok(RawMessage {
        id: r.get(0)?,
        chat_id: r.get(1)?,
        parent_id: r.get(2)?,
        role: r.get(3)?,
        content: r.get(4)?,
        reasoning: r.get(5)?,
        status: r.get(6)?,
        error: r.get(7)?,
        metrics: r.get(8)?,
        model: r.get(9)?,
        created_at: r.get(10)?,
        updated_at: r.get(11)?,
        tool_calls: r.get(12)?,
        tool_call_id: r.get(13)?,
        settings: r.get(14)?,
    })
}

impl RawMessage {
    fn finish(self) -> Result<StoredMessage> {
        Ok(StoredMessage {
            id: self.id,
            chat_id: self.chat_id,
            parent_id: self.parent_id,
            role: parse_role(&self.role)?,
            content: self.content,
            reasoning: self.reasoning,
            status: Status::parse(&self.status)?,
            error: self.error,
            metrics: self.metrics.as_deref().map(serde_json::from_str).transpose()?,
            model: self.model,
            tool_calls: self.tool_calls.as_deref().map(serde_json::from_str).transpose()?.unwrap_or_default(),
            tool_call_id: self.tool_call_id,
            settings: self.settings.as_deref().map(serde_json::from_str).transpose()?,
            created_at: self.created_at,
            updated_at: self.updated_at,
        })
    }
}

#[cfg(test)]
mod tests;
