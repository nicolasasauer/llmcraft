//! Zeilenweises Lesen von Antwortströmen und der gemeinsame Teil für
//! OpenAI-kompatible Server (LM Studio, llama-server).

use futures_util::StreamExt;
use llmc_core::{Event, Fact, Metrics, Phase};
use serde_json::Value;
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
    Ok(tail)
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
