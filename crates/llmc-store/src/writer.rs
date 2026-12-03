//! Schreibt eine laufende Antwort fort, während der Stream läuft.

use crate::{AnswerState, MessageId, Status, Store};
use llmc_core::{Event, Metrics, ToolCall};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Abstand zwischen zwei Schreibvorgängen während des Streams.
pub const FLUSH_INTERVAL: Duration = Duration::from_millis(300);

/// Nimmt die Ereignisse einer Antwort entgegen und schreibt Text und
/// Denkschritte höchstens alle [`FLUSH_INTERVAL`] in die Datenbank.
///
/// Wird der Schreiber verworfen, ohne abgeschlossen zu sein (Abbruch durch den
/// Nutzer, abgebrochene Aufgabe), speichert er den bisherigen Stand als
/// `cancelled`. Endet der Prozess hart, bleibt die Antwort `streaming` und wird
/// beim nächsten Start als `interrupted` markiert.
pub struct AnswerWriter {
    store: Arc<Store>,
    id: MessageId,
    text: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
    interval: Duration,
    last_flush: Instant,
    dirty: bool,
    closed: bool,
    write_error: Option<String>,
}

impl AnswerWriter {
    /// Für eine mit [`Store::begin_answer`] angelegte Antwort.
    pub fn new(store: Arc<Store>, id: MessageId) -> Self {
        Self::with_interval(store, id, FLUSH_INTERVAL)
    }

    pub fn with_interval(store: Arc<Store>, id: MessageId, interval: Duration) -> Self {
        AnswerWriter {
            store,
            id,
            text: String::new(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            interval,
            last_flush: Instant::now(),
            dirty: false,
            closed: false,
            write_error: None,
        }
    }

    pub fn id(&self) -> MessageId {
        self.id
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn reasoning(&self) -> &str {
        &self.reasoning
    }

    /// Tool-Aufrufe des Modells in dieser Antwort.
    pub fn tool_calls(&self) -> &[ToolCall] {
        &self.tool_calls
    }

    fn state(&self) -> AnswerState<'_> {
        AnswerState { content: &self.text, reasoning: &self.reasoning, tool_calls: &self.tool_calls }
    }

    /// Der erste Schreibfehler, falls einer auftrat. Die Antwort läuft
    /// trotzdem weiter; die Oberfläche kann den Grund zeigen.
    pub fn write_error(&self) -> Option<&str> {
        self.write_error.as_deref()
    }

    /// Ein Ereignis aus dem Stream. `Done` und `Error` schließen die Antwort ab.
    pub fn on_event(&mut self, ev: &Event) {
        match ev {
            Event::Delta { text } => {
                self.text.push_str(text);
                self.dirty = true;
            }
            Event::Reasoning { text } => {
                self.reasoning.push_str(text);
                self.dirty = true;
            }
            // Lebenszeichen: auch ohne neuen Text fortschreiben, damit die
            // Antwort nicht als hängengeblieben gilt.
            Event::Heartbeat => self.dirty = true,
            Event::ToolCall { call } => {
                self.tool_calls.push(call.clone());
                self.dirty = true;
            }
            // Tool-Ergebnisse sind eigene Nachrichten (`Store::add_tool_result`),
            // die die Agent-Schleife anlegt, nicht Teil dieser Antwort; eine
            // Freigabe-Anfrage ist ein Zustand, kein Inhalt.
            Event::Status { .. } | Event::ToolResult { .. } | Event::ApprovalNeeded { .. } => {}
            Event::Done { metrics } => {
                self.done(metrics);
                return;
            }
            Event::Error { message } => {
                self.fail(Status::Error, message);
                return;
            }
        }
        if self.dirty && self.last_flush.elapsed() >= self.interval {
            self.flush();
        }
    }

    /// Schreibt den bisherigen Stand sofort.
    pub fn flush(&mut self) {
        if self.closed {
            return;
        }
        let r = self.store.update_answer(self.id, &self.text, &self.reasoning, &self.tool_calls);
        self.note(r);
        self.dirty = false;
        self.last_flush = Instant::now();
    }

    /// Erfolgreich fertig, mit Messwerten.
    pub fn done(&mut self, metrics: &Metrics) {
        if self.closed {
            return;
        }
        let r = self.store.finish_answer(self.id, &self.state(), metrics);
        self.note(r);
        self.closed = true;
    }

    /// Mit Grund beendet: Fehler, Abbruch oder Unterbrechung.
    pub fn fail(&mut self, status: Status, reason: &str) {
        if self.closed {
            return;
        }
        let r = self.store.fail_answer(self.id, &self.state(), status, reason);
        self.note(r);
        self.closed = true;
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }

    fn note(&mut self, r: crate::Result<()>) {
        if let Err(e) = r {
            self.write_error.get_or_insert_with(|| e.to_string());
        }
    }
}

impl Drop for AnswerWriter {
    fn drop(&mut self) {
        if !self.closed {
            self.fail(Status::Cancelled, "abgebrochen");
        }
    }
}
