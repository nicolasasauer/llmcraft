//! Zeilenweises Lesen von Antwortströmen und der gemeinsame Teil für
//! OpenAI-kompatible Server (LM Studio, llama-server).

use futures_util::StreamExt;
use llmc_core::{ChatMessage, Event, Fact, Metrics, Phase, Role, ToolCall, ToolDef};
use serde_json::{json, Value};
use std::pin::Pin;
use std::time::Instant;
use tokio::sync::mpsc;

type ByteStream = Pin<Box<dyn futures_util::Stream<Item = reqwest::Result<Vec<u8>>> + Send>>;

/// Liefert eine HTTP-Antwort Zeile für Zeile (NDJSON oder SSE).
pub(crate) struct Lines {
    stream: ByteStream,
    buf: Vec<u8>,
    done: bool,
}

impl Lines {
    pub fn new(resp: reqwest::Response) -> Self {
        Self { stream: Box::pin(resp.bytes_stream().map(|r| r.map(|b| b.to_vec()))), buf: Vec::new(), done: false }
    }

    /// Nächste nicht-leere Zeile, `Ok(None)` am Ende.
    pub async fn next(&mut self) -> Result<Option<String>, String> {
        loop {
            if let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = self.buf.drain(..=pos).collect();
                let s = String::from_utf8_lossy(&line).trim().to_string();
                if s.is_empty() {
                    continue;
                }
                return Ok(Some(s));
            }
            if self.done {
                if self.buf.is_empty() {
                    return Ok(None);
                }
                let s = String::from_utf8_lossy(&std::mem::take(&mut self.buf)).trim().to_string();
                return Ok((!s.is_empty()).then_some(s));
            }
            match self.stream.next().await {
                Some(Ok(chunk)) => self.buf.extend_from_slice(&chunk),
                Some(Err(e)) => return Err(format!("Verbindung abgebrochen: {e}")),
                None => self.done = true,
            }
        }
    }
}

pub(crate) fn role_name(r: Role) -> &'static str {
    match r {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

/// Verlauf im Format der OpenAI-API, mit Tool-Aufrufen und -Ergebnissen.
pub(crate) fn openai_messages(messages: &[ChatMessage]) -> Vec<Value> {
    messages
        .iter()
        .map(|m| {
            let mut v = json!({"role": role_name(m.role), "content": m.content});
            if !m.tool_calls.is_empty() {
                v["tool_calls"] = m
                    .tool_calls
                    .iter()
                    .map(|c| json!({"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}))
                    .collect();
            }
            if let Some(id) = &m.tool_call_id {
                v["tool_call_id"] = json!(id);
            }
            v
        })
        .collect()
}

pub(crate) fn openai_tools(tools: &[ToolDef]) -> Value {
    tools.iter().map(ToolDef::to_openai).collect()
}

/// Sammelt `delta.tool_calls`, die in Stücken kommen (Name und Argumente
/// verteilt über viele Zeilen, zugeordnet über `index`).
#[derive(Default)]
pub(crate) struct ToolCallAcc {
    calls: Vec<ToolCall>,
}

impl ToolCallAcc {
    pub fn push(&mut self, deltas: &Value) {
        let Some(list) = deltas.as_array() else { return };
        for (pos, d) in list.iter().enumerate() {
            let i = d["index"].as_u64().map(|i| i as usize).unwrap_or(pos);
            while self.calls.len() <= i {
                self.calls.push(ToolCall { id: String::new(), name: String::new(), arguments: String::new() });
            }
            let c = &mut self.calls[i];
            if let Some(id) = d["id"].as_str().filter(|s| !s.is_empty()) {
                c.id = id.to_string();
            }
            if let Some(n) = d["function"]["name"].as_str() {
                c.name.push_str(n);
            }
            match &d["function"]["arguments"] {
                Value::String(a) => c.arguments.push_str(a),
                // Manche Server schicken ein Objekt statt Text.
                a @ Value::Object(_) => c.arguments = a.to_string(),
                _ => {}
            }
        }
    }

    pub fn finish(self) -> Vec<ToolCall> {
        self.calls
            .into_iter()
            .enumerate()
            .filter(|(_, c)| !c.name.is_empty())
            .map(|(i, mut c)| {
                if c.id.is_empty() {
                    c.id = format!("call_{i}");
                }
                if c.arguments.trim().is_empty() {
                    c.arguments = "{}".into();
                }
                c
            })
            .collect()
    }
}

/// Was ein OpenAI-kompatibler Strom am Ende über sich verrät.
#[derive(Default)]
pub(crate) struct StreamTail {
    pub usage: Option<Value>,
    /// LM Studio: `stats`; llama-server: `timings`.
    pub extra: Option<Value>,
    pub finish_reason: Option<String>,
}

/// Liest einen OpenAI-kompatiblen SSE-Strom (`data: {…}`), schickt Deltas und
/// Denkschritte und gibt am Ende Nutzungsdaten zurück. Phasen `Generating`
/// werden beim ersten Token gemeldet; `first_token` hält den Zeitpunkt fest.
pub(crate) async fn pump_openai(
    resp: reqwest::Response,
    tx: &mpsc::Sender<Event>,
    first_token: &mut Option<Instant>,
) -> Result<StreamTail, String> {
    let mut lines = Lines::new(resp);
    let mut tail = StreamTail::default();
    let mut calls = ToolCallAcc::default();
    while let Some(line) = lines.next().await? {
        let Some(data) = line.strip_prefix("data:") else { continue };
        let data = data.trim();
        if data == "[DONE]" {
            break;
        }
        let v: Value = serde_json::from_str(data).map_err(|e| format!("unlesbare Antwortzeile: {e}"))?;
        if let Some(err) = v.get("error") {
            let msg = err.get("message").and_then(Value::as_str).map(str::to_owned).unwrap_or_else(|| err.to_string());
            return Err(msg);
        }
        if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
            tail.usage = Some(u.clone());
        }
        for key in ["stats", "timings"] {
            if let Some(s) = v.get(key).filter(|s| !s.is_null()) {
                tail.extra = Some(s.clone());
            }
        }
        let Some(choice) = v.get("choices").and_then(|c| c.get(0)) else { continue };
        if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
            tail.finish_reason = Some(fr.to_string());
        }
        let delta = choice.get("delta").cloned().unwrap_or(Value::Null);
        if let Some(tc) = delta.get("tool_calls").filter(|t| !t.is_null()) {
            if first_token.is_none() {
                *first_token = Some(Instant::now());
                let _ = tx.send(Event::status(Phase::Generating)).await;
            }
            calls.push(tc);
        }
        let reasoning = delta.get("reasoning_content").or_else(|| delta.get("reasoning")).and_then(Value::as_str);
        let content = delta.get("content").and_then(Value::as_str);
        for (text, is_reasoning) in [(reasoning, true), (content, false)] {
            let Some(text) = text.filter(|t| !t.is_empty()) else { continue };
            if first_token.is_none() {
                *first_token = Some(Instant::now());
                let _ = tx.send(Event::status(Phase::Generating)).await;
            }
            let ev = if is_reasoning {
                Event::Reasoning { text: text.to_string() }
            } else {
                Event::Delta { text: text.to_string() }
            };
            if tx.send(ev).await.is_err() {
                return Err("Empfänger beendet".into());
            }
        }
    }
    // Aufrufe erst am Ende melden: Vorher sind die Argumente unvollständig.
    for call in calls.finish() {
        if tx.send(Event::ToolCall { call }).await.is_err() {
            return Err("Empfänger beendet".into());
        }
    }
    Ok(tail)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collects_streamed_tool_calls() {
        let mut acc = ToolCallAcc::default();
        acc.push(&json!([{"index": 0, "id": "a", "type": "function", "function": {"name": "wetter", "arguments": ""}}]));
        acc.push(&json!([{"index": 0, "function": {"arguments": "{\"ort\":"}}]));
        acc.push(&json!([{"index": 0, "function": {"arguments": "\"Bonn\"}"}}]));
        acc.push(&json!([{"index": 1, "function": {"name": "zeit"}}]));
        let calls = acc.finish();
        assert_eq!(calls.len(), 2);
        assert_eq!((calls[0].id.as_str(), calls[0].name.as_str(), calls[0].arguments.as_str()), ("a", "wetter", r#"{"ort":"Bonn"}"#));
        assert_eq!((calls[1].id.as_str(), calls[1].arguments.as_str()), ("call_1", "{}"));
    }

    #[test]
    fn openai_history_with_tools() {
        let call = ToolCall { id: "a".into(), name: "wetter".into(), arguments: "{}".into() };
        let msgs = openai_messages(&[ChatMessage::assistant_calls("", vec![call]), ChatMessage::tool_result("a", "12 Grad")]);
        assert_eq!(msgs[0]["tool_calls"][0]["function"]["name"], "wetter");
        assert_eq!(msgs[0]["tool_calls"][0]["function"]["arguments"], "{}");
        assert_eq!(msgs[1], json!({"role": "tool", "content": "12 Grad", "tool_call_id": "a"}));
    }
}

/// Metriken aus dem, was der Client selbst gemessen hat, plus `usage`.
pub(crate) fn base_metrics(start: Instant, first_token: Option<Instant>, tail: &StreamTail, source: &str) -> Metrics {
    let mut m = Metrics::unknown(&format!("{source} meldet den Wert nicht"));
    m.total_ms = Fact::known(crate::ms_since(start));
    m.time_to_first_token_ms = match first_token {
        Some(t) => Fact::known((t - start).as_secs_f64() * 1000.0),
        None => Fact::unknown("kein Token erzeugt"),
    };
    if let Some(u) = &tail.usage {
        if let Some(p) = u.get("prompt_tokens").and_then(Value::as_u64) {
            m.prompt_tokens = Fact::known(p);
        }
        if let Some(c) = u.get("completion_tokens").and_then(Value::as_u64) {
            m.completion_tokens = Fact::known(c);
        }
    }
    if let Some(fr) = &tail.finish_reason {
        m.stop_reason = Fact::known(fr.clone());
    }
    m
}
