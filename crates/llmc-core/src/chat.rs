//! Anfragen und der Ereignisstrom einer Antwort.

use crate::Fact;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into() }
    }
}

/// Wie viel des Modells auf die GPU soll.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuMode {
    /// Das Backend entscheidet.
    #[default]
    Auto,
    /// Alle Schichten auf die GPU.
    Max,
    /// Nur CPU.
    Off,
}

/// Feste Liste von Ladeoptionen. Bewusst keine durchgereichten Backend-Optionen.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LoadOptions {
    pub context_length: Option<u32>,
    pub gpu: GpuMode,
    /// Wie lange das Modell nach der letzten Anfrage geladen bleibt, in
    /// Sekunden (höchstens [`MAX_KEEP_ALIVE_SECS`]). `0` entlädt gleich nach
    /// der Antwort. Ohne Angabe gilt der bisherige Wert des Modells, bei einem
    /// frisch geladenen [`DEFAULT_KEEP_ALIVE_SECS`]. Unbegrenzt hält nur das
    /// Anheften (`models.pin`).
    #[serde(default)]
    pub keep_alive: Option<u32>,
}

/// Obergrenze für `keep_alive`: ein Tag.
pub const MAX_KEEP_ALIVE_SECS: u32 = 24 * 60 * 60;

/// Haltedauer, wenn keine angegeben ist: fünf Minuten (wie bei Ollama).
pub const DEFAULT_KEEP_ALIVE_SECS: u32 = 5 * 60;

impl LoadOptions {
    /// Prüft die Obergrenzen. `Err` ist eine Begründung für den Nutzer.
    pub fn check(&self) -> Result<(), String> {
        if self.context_length.is_some_and(|c| !(256..=1_048_576).contains(&c)) {
            return Err("context_length muss zwischen 256 und 1048576 liegen".into());
        }
        if self.keep_alive.is_some_and(|k| k > MAX_KEEP_ALIVE_SECS) {
            return Err(format!(
                "keep_alive darf höchstens {MAX_KEEP_ALIVE_SECS} s (ein Tag) sein; länger hält nur das Anheften (models.pin)"
            ));
        }
        Ok(())
    }
}

/// Liest eine Haltedauer: Sekunden als Zahl (`300`) oder mit Einheit
/// (`30s`, `5m`, `2h`). Negative Werte („für immer“, wie bei Ollama) werden
/// abgelehnt: dafür gibt es das Anheften.
pub fn parse_keep_alive(text: &str) -> Result<u32, String> {
    let t = text.trim();
    if t.starts_with('-') {
        return Err("keep_alive darf nicht negativ sein; für unbegrenzt das Modell anheften (models.pin)".into());
    }
    let (num, factor) = match t.char_indices().last() {
        Some((i, 's')) => (&t[..i], 1),
        Some((i, 'm')) => (&t[..i], 60),
        Some((i, 'h')) => (&t[..i], 3600),
        _ => (t, 1),
    };
    let n: u64 = num.trim().parse().map_err(|_| format!("keep_alive {text:?} ist keine Dauer (z. B. 300, 30s, 5m, 2h)"))?;
    let secs = n.saturating_mul(factor);
    if secs > MAX_KEEP_ALIVE_SECS as u64 {
        return Err(format!(
            "keep_alive darf höchstens {MAX_KEEP_ALIVE_SECS} s (ein Tag) sein; länger hält nur das Anheften (models.pin)"
        ));
    }
    Ok(secs as u32)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Sampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<u32>,
    pub seed: Option<u64>,
    /// Texte, bei denen die Antwort endet (höchstens einige wenige).
    #[serde(default)]
    pub stop: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    /// Modell-ID innerhalb des Backends (ohne Präfix).
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub sampling: Sampling,
    pub load: LoadOptions,
    /// Denkschritte anfordern: `None` = je nach Fähigkeit des Modells.
    pub think: Option<bool>,
}

/// Phasen des Sendevorgangs. Kein erfundener Fortschrittsbalken, aber auch kein
/// stilles Warten.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Queued,
    Accepted,
    LoadingModel,
    ProcessingPrompt,
    Generating,
}

impl Phase {
    pub fn label(self) -> &'static str {
        match self {
            Phase::Queued => "wartet",
            Phase::Accepted => "angenommen",
            Phase::LoadingModel => "lädt Modell",
            Phase::ProcessingPrompt => "liest Prompt",
            Phase::Generating => "schreibt",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Metrics {
    pub total_ms: Fact<f64>,
    pub load_ms: Fact<f64>,
    pub time_to_first_token_ms: Fact<f64>,
    pub prompt_tokens: Fact<u64>,
    pub completion_tokens: Fact<u64>,
    pub prompt_tokens_per_second: Fact<f64>,
    pub tokens_per_second: Fact<f64>,
    pub stop_reason: Fact<String>,
}

impl Metrics {
    pub fn unknown(note: &str) -> Self {
        Self {
            total_ms: Fact::unknown(note),
            load_ms: Fact::unknown(note),
            time_to_first_token_ms: Fact::unknown(note),
            prompt_tokens: Fact::unknown(note),
            completion_tokens: Fact::unknown(note),
            prompt_tokens_per_second: Fact::unknown(note),
            tokens_per_second: Fact::unknown(note),
            stop_reason: Fact::unknown(note),
        }
    }
}

/// Ein Ereignis im Antwortstrom.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    Status { phase: Phase, note: Option<String> },
    /// Denkschritt: wird gezeigt und gespeichert, gehört aber nicht in die
    /// Antwort und nicht in den nächsten Prompt.
    Reasoning { text: String },
    Delta { text: String },
    /// Lebenszeichen bei Stille: trennt „rechnet noch“ von „hängt“.
    Heartbeat,
    Done { metrics: Metrics },
    /// Fehler als Ereignis mit Grund, nicht als abgerissene Verbindung.
    Error { message: String },
}

impl Event {
    pub fn status(phase: Phase) -> Self {
        Event::Status { phase, note: None }
    }

    pub fn status_note(phase: Phase, note: impl Into<String>) -> Self {
        Event::Status { phase, note: Some(note.into()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_alive_parses_units_and_respects_the_limit() {
        assert_eq!(parse_keep_alive("300"), Ok(300));
        assert_eq!(parse_keep_alive("30s"), Ok(30));
        assert_eq!(parse_keep_alive("5m"), Ok(300));
        assert_eq!(parse_keep_alive("2h"), Ok(7200));
        assert_eq!(parse_keep_alive("0"), Ok(0));
        assert!(parse_keep_alive("-1").is_err());
        assert!(parse_keep_alive("25h").is_err());
        assert!(parse_keep_alive("bald").is_err());
        assert!(LoadOptions { keep_alive: Some(MAX_KEEP_ALIVE_SECS + 1), ..Default::default() }.check().is_err());
        assert!(LoadOptions { keep_alive: Some(60), ..Default::default() }.check().is_ok());
    }
}
