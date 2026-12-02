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
}

/// Sampling-Parameter. `None` heißt immer: Vorgabe des Backends.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Sampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    /// Nur die k wahrscheinlichsten Tokens; 0 = aus.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// Tokens unter diesem Anteil der höchsten Wahrscheinlichkeit fallen weg; 0 = aus.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    /// Wiederholungsstrafe wie bei llama.cpp; 1 = aus.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    /// So viele letzte Tokens zählen für die Wiederholungsstrafe; 0 = aus.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_last_n: Option<u32>,
    pub max_tokens: Option<u32>,
    pub seed: Option<u64>,
    /// Texte, bei denen die Antwort endet (höchstens einige wenige).
    #[serde(default)]
    pub stop: Vec<String>,
}

impl Sampling {
    /// Prüft die Grenzen. `Err` nennt den Grund, für Fehlermeldungen und HTTP 400.
    pub fn validate(&self) -> Result<(), String> {
        fn check(name: &str, v: Option<f32>, ok: impl Fn(f32) -> bool, range: &str) -> Result<(), String> {
            match v {
                Some(x) if !x.is_finite() || !ok(x) => Err(format!("{name} muss {range} sein, nicht {x}")),
                _ => Ok(()),
            }
        }
        check("temperature", self.temperature, |x| x >= 0.0, "≥ 0")?;
        check("top_p", self.top_p, |x| (0.0..=1.0).contains(&x), "zwischen 0 und 1")?;
        check("min_p", self.min_p, |x| (0.0..=1.0).contains(&x), "zwischen 0 und 1")?;
        check("repeat_penalty", self.repeat_penalty, |x| x > 0.0 && x <= 10.0, "größer als 0 und höchstens 10 (1 = aus)")?;
        if self.max_tokens == Some(0) {
            return Err("max_tokens muss mindestens 1 sein".into());
        }
        Ok(())
    }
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
    use super::Sampling;

    #[test]
    fn sampling_bounds() {
        assert!(Sampling::default().validate().is_ok());
        let ok = Sampling { temperature: Some(0.0), top_p: Some(1.0), top_k: Some(0), min_p: Some(0.0), repeat_penalty: Some(1.1), repeat_last_n: Some(0), ..Default::default() };
        assert!(ok.validate().is_ok());
        for bad in [
            Sampling { temperature: Some(-0.1), ..Default::default() },
            Sampling { temperature: Some(f32::NAN), ..Default::default() },
            Sampling { top_p: Some(1.5), ..Default::default() },
            Sampling { min_p: Some(-0.01), ..Default::default() },
            Sampling { repeat_penalty: Some(0.0), ..Default::default() },
            Sampling { max_tokens: Some(0), ..Default::default() },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
        assert!(Sampling { min_p: Some(2.0), ..Default::default() }.validate().unwrap_err().contains("min_p"));
    }

    #[test]
    fn old_json_still_reads() {
        let s: Sampling = serde_json::from_str(r#"{"temperature":0.5,"top_p":null,"max_tokens":null,"seed":null}"#).unwrap();
        assert_eq!(s.temperature, Some(0.5));
        assert_eq!(s.top_k, None);
    }
}
