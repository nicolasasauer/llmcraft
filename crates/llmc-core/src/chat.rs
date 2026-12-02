//! Anfragen und der Ereignisstrom einer Antwort.

use crate::Fact;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    /// Ergebnis eines Tool-Aufrufs, das an das Modell zurückgeht.
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    /// Nur bei `Assistant`: Tools, die das Modell in dieser Antwort aufgerufen hat.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Nur bei `Tool`: auf welchen Aufruf (`ToolCall::id`) das Ergebnis antwortet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into(), tool_calls: Vec::new(), tool_call_id: None }
    }

    /// Antwort des Modells, die Tools aufruft (der Text davor darf leer sein).
    pub fn assistant_calls(content: impl Into<String>, calls: Vec<ToolCall>) -> Self {
        Self { tool_calls: calls, ..Self::new(Role::Assistant, content) }
    }

    /// Ergebnis eines Tool-Aufrufs.
    pub fn tool_result(call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self { tool_call_id: Some(call_id.into()), ..Self::new(Role::Tool, content) }
    }
}

/// Ein Tool, das das Modell aufrufen darf (wie `function` in der OpenAI-API).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDef {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON-Schema der Argumente.
    #[serde(default = "empty_object_schema")]
    pub parameters: serde_json::Value,
}

fn empty_object_schema() -> serde_json::Value {
    serde_json::json!({"type": "object", "properties": {}})
}

impl ToolDef {
    /// Die Form, in der OpenAI-kompatible Server und die meisten Chat-Vorlagen
    /// ein Tool erwarten: `{"type": "function", "function": {…}}`.
    pub fn to_openai(&self) -> serde_json::Value {
        let mut f = serde_json::Map::new();
        f.insert("name".into(), self.name.clone().into());
        if let Some(d) = &self.description {
            f.insert("description".into(), d.clone().into());
        }
        f.insert("parameters".into(), self.parameters.clone());
        serde_json::json!({"type": "function", "function": f})
    }
}

/// Ein Tool-Aufruf des Modells.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Kennung, mit der das Ergebnis dem Aufruf zugeordnet wird.
    pub id: String,
    pub name: String,
    /// Argumente als JSON-Text, so wie das Backend sie liefert. Bewusst kein
    /// geparster Wert: Ungültiges JSON wird nicht still repariert, sondern
    /// beim Ausführen mit Grund abgelehnt.
    pub arguments: String,
}

/// Name des Tools zu einem Ergebnis: sucht den Aufruf mit `call_id` im Verlauf.
/// Manche Backends (Ollama) wollen den Namen statt der Kennung.
pub fn tool_name_for<'a>(messages: &'a [ChatMessage], call_id: &str) -> Option<&'a str> {
    messages.iter().flat_map(|m| &m.tool_calls).find(|c| c.id == call_id).map(|c| c.name.as_str())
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
    /// Tools, die das Modell aufrufen darf. Leer: keine Tools. Kann ein Backend
    /// oder Modell keine Tools, endet die Anfrage mit `Error` und Grund statt
    /// die Tools still wegzulassen.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDef>,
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
    /// Das Modell ruft ein Tool auf. Ausgeführt wird es nicht vom Backend,
    /// sondern von dem, der die Anfrage gestellt hat (Agent-Schleife, Client).
    ToolCall { call: ToolCall },
    /// Ergebnis eines ausgeführten Tools (meldet die Agent-Schleife).
    ToolResult {
        call_id: String,
        content: String,
        /// Das Tool ist gescheitert; `content` nennt den Grund.
        is_error: bool,
    },
    /// Ein Aufruf wartet auf die Freigabe durch den Nutzer (Agent-Schleife).
    ApprovalNeeded { call: ToolCall, reason: String },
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

    #[test]
    fn plain_messages_stay_plain() {
        let m = ChatMessage::new(Role::User, "Hi");
        assert_eq!(serde_json::to_string(&m).unwrap(), r#"{"role":"user","content":"Hi"}"#);
        let back: ChatMessage = serde_json::from_str(r#"{"role":"user","content":"Hi"}"#).unwrap();
        assert!(back.tool_calls.is_empty() && back.tool_call_id.is_none());
    }

    #[test]
    fn tool_events_and_names() {
        let call = ToolCall { id: "c1".into(), name: "wetter".into(), arguments: r#"{"ort":"Bonn"}"#.into() };
        let ev = serde_json::to_value(Event::ToolCall { call: call.clone() }).unwrap();
        assert_eq!(ev["type"], "tool_call");
        assert_eq!(ev["call"]["name"], "wetter");
        let hist = vec![ChatMessage::assistant_calls("", vec![call]), ChatMessage::tool_result("c1", "12 Grad")];
        assert_eq!(tool_name_for(&hist, "c1"), Some("wetter"));
        assert_eq!(tool_name_for(&hist, "x"), None);
    }

    #[test]
    fn tool_def_openai_form_keeps_order() {
        let t: ToolDef = serde_json::from_str(
            r#"{"name":"f","description":"d","parameters":{"type":"object","properties":{"b":{},"a":{}}}}"#,
        )
        .unwrap();
        let s = serde_json::to_string(&t.to_openai()).unwrap();
        assert_eq!(
            s,
            r#"{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{"b":{},"a":{}}}}}"#
        );
        let bare: ToolDef = serde_json::from_str(r#"{"name":"g"}"#).unwrap();
        assert_eq!(bare.parameters["type"], "object");
    }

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
