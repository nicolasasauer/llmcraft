//! Adapter für einen laufenden Ollama-Server.

use crate::sse::{role_name, Lines};
use crate::{http, Backend, BackendHealth, ModelEntry, ModelState};
use async_trait::async_trait;
use llmc_core::{tool_name_for, ChatMessage, ChatRequest, Event, Fact, GpuMode, Metrics, Phase, Sampling, ToolCall, ToolDef};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::Instant;
use tokio::sync::mpsc;

pub struct Ollama {
    base: String,
    http: reqwest::Client,
}

impl Ollama {
    /// `OLLAMA_HOST` wie Ollama selbst, sonst `127.0.0.1:11434`.
    pub fn from_env() -> Self {
        let raw = std::env::var("OLLAMA_HOST").unwrap_or_default();
        Self { base: normalize_host(&raw), http: http() }
    }

    async fn get_json(&self, path: &str) -> Result<Value, String> {
        let resp = self.http.get(format!("{}{path}", self.base)).send().await.map_err(crate::request_error)?;
        if !resp.status().is_success() {
            return Err(format!("{path}: HTTP {}", resp.status()));
        }
        resp.json().await.map_err(|e| e.to_string())
    }

    /// Geladene Modelle: Name → Eintrag aus `/api/ps`.
    async fn loaded(&self) -> Result<HashMap<String, Value>, String> {
        let ps = self.get_json("/api/ps").await?;
        Ok(ps["models"]
            .as_array()
            .map(|a| a.iter().filter_map(|m| Some((m["name"].as_str()?.to_string(), m.clone()))).collect())
            .unwrap_or_default())
    }
}

fn normalize_host(raw: &str) -> String {
    let raw = raw.trim().trim_end_matches('/');
    if raw.is_empty() {
        return "http://127.0.0.1:11434".into();
    }
    let with_scheme = if raw.starts_with("http://") || raw.starts_with("https://") {
        raw.to_string()
    } else {
        format!("http://{raw}")
    };
    // 0.0.0.0 ist eine Lausch-Adresse, keine Zieladresse.
    let fixed = with_scheme.replace("://0.0.0.0", "://127.0.0.1");
    let has_port = fixed.rsplit_once(':').is_some_and(|(_, p)| p.chars().all(|c| c.is_ascii_digit()));
    if has_port {
        fixed
    } else {
        format!("{fixed}:11434")
    }
}

fn caps(m: &Value) -> Option<Vec<String>> {
    m["capabilities"].as_array().map(|a| a.iter().filter_map(|c| c.as_str().map(str::to_owned)).collect())
}

#[async_trait]
impl Backend for Ollama {
    fn id(&self) -> &'static str {
        "ollama"
    }

    async fn health(&self) -> BackendHealth {
        match self.get_json("/api/version").await {
            Ok(v) => BackendHealth {
                backend: "ollama",
                reachable: true,
                version: v["version"].as_str().map(str::to_owned),
                message: Some(self.base.clone()),
                hint: None,
            },
            Err(e) => BackendHealth {
                backend: "ollama",
                reachable: false,
                version: None,
                message: Some(format!("{}: {e}", self.base)),
                hint: Some("Ollama starten (`ollama serve`) oder OLLAMA_HOST setzen".into()),
            },
        }
    }

    async fn models(&self) -> Result<Vec<ModelEntry>, String> {
        let tags = self.get_json("/api/tags").await?;
        let loaded = self.loaded().await.unwrap_or_default();
        let list = tags["models"].as_array().cloned().unwrap_or_default();
        Ok(list
            .iter()
            .filter_map(|m| {
                let name = m["name"].as_str()?.to_string();
                let d = &m["details"];
                let s = |v: &Value, what: &str| {
                    Fact::from_option(v.as_str().filter(|s| !s.is_empty()).map(str::to_owned), format!("Ollama nennt {what} nicht"))
                };
                let ps = loaded.get(&name);
                let caps = caps(m);
                let cap = |c: &str| match &caps {
                    Some(list) => Fact::known(list.iter().any(|x| x == c)),
                    None => Fact::unsupported("diese Ollama-Version meldet keine Fähigkeiten"),
                };
                Some(ModelEntry {
                    backend: "ollama",
                    state: if ps.is_some() { ModelState::Loaded } else { ModelState::NotLoaded },
                    architecture: s(&d["family"], "die Familie"),
                    parameter_size: s(&d["parameter_size"], "die Größe"),
                    quantization: s(&d["quantization_level"], "die Quantisierung"),
                    disk_bytes: Fact::from_option(m["size"].as_u64(), "Ollama nennt die Dateigröße nicht"),
                    vram_bytes: match ps {
                        Some(p) => Fact::from_option(p["size_vram"].as_u64(), "size_vram fehlt"),
                        None => Fact::unknown("nicht geladen"),
                    },
                    context_length: Fact::from_option(
                        ps.and_then(|p| p["context_length"].as_u64()).or(d["context_length"].as_u64()),
                        "Ollama nennt die Kontextlänge hier nicht",
                    ),
                    thinking: cap("thinking"),
                    tools: cap("tools"),
                    path: None,
                    id: name,
                })
            })
            .collect())
    }

    async fn chat(&self, req: ChatRequest, tx: mpsc::Sender<Event>) {
        let start = Instant::now();
        let loaded = self.loaded().await.unwrap_or_default();
        let was_loaded = loaded.contains_key(&req.model);

        // Denkschritte: Ollama liefert `thinking` nur auf Anforderung; ein
        // Reasoning-Modell antwortet sonst mit leerem Inhalt.
        let mut think = req.think;
        if think.is_none() {
            if let Ok(info) = self.http.post(format!("{}/api/show", self.base)).json(&json!({"model": req.model})).send().await {
                if let Ok(v) = info.json::<Value>().await {
                    if caps(&v).is_some_and(|c| c.iter().any(|x| x == "thinking")) {
                        think = Some(true);
                    }
                }
            }
        }

        let mut options = sampling_options(&req.sampling);
        if let Some(c) = req.load.context_length {
            options.insert("num_ctx".into(), json!(c));
        }
        match req.load.gpu {
            GpuMode::Auto => {}
            GpuMode::Max => {
                options.insert("num_gpu".into(), json!(999));
            }
            GpuMode::Off => {
                options.insert("num_gpu".into(), json!(0));
            }
        }
        let messages = match ollama_messages(&req.messages) {
            Ok(m) => m,
            Err(e) => {
                let _ = tx.send(Event::Error { message: e }).await;
                return;
            }
        };
        let mut body = json!({"model": req.model, "messages": messages, "stream": true, "options": options});
        if let Some(t) = think {
            body["think"] = json!(t);
        }
        // Kann das Modell keine Tools, lehnt Ollama mit Grund ab; der kommt als Fehler durch.
        if !req.tools.is_empty() {
            body["tools"] = req.tools.iter().map(ToolDef::to_openai).collect();
        }

        if !was_loaded {
            let _ = tx.send(Event::status_note(Phase::LoadingModel, "Modell ist nicht im Speicher und wird geladen")).await;
        }
        let resp = match self.http.post(format!("{}/api/chat", self.base)).json(&body).send().await {
            Ok(r) => r,
            Err(e) => {
                let _ = tx.send(Event::Error { message: format!("Ollama nicht erreichbar: {e}") }).await;
                return;
            }
        };
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            let msg = serde_json::from_str::<Value>(&text)
                .ok()
                .and_then(|v| v["error"].as_str().map(str::to_owned))
                .unwrap_or(text);
            let _ = tx.send(Event::Error { message: format!("Ollama: HTTP {status}: {msg}") }).await;
            return;
        }
        // Ollama antwortet erst, wenn das Modell geladen ist; die Ladephase wird
        // deshalb schon vor der Anfrage gemeldet (siehe oben).
        let _ = tx.send(Event::status(Phase::Accepted)).await;
        let _ = tx.send(Event::status(Phase::ProcessingPrompt)).await;

        let mut lines = Lines::new(resp);
        let mut first: Option<Instant> = None;
        let mut n_calls = 0usize;
        loop {
            let line = match lines.next().await {
                Ok(Some(l)) => l,
                Ok(None) => {
                    let _ = tx.send(Event::Error { message: "Ollama hat den Strom ohne Abschluss beendet".into() }).await;
                    return;
                }
                Err(e) => {
                    let _ = tx.send(Event::Error { message: e }).await;
                    return;
                }
            };
            let v: Value = match serde_json::from_str(&line) {
                Ok(v) => v,
                Err(e) => {
                    let _ = tx.send(Event::Error { message: format!("unlesbare Zeile von Ollama: {e}") }).await;
                    return;
                }
            };
            if let Some(err) = v["error"].as_str() {
                let _ = tx.send(Event::Error { message: err.to_string() }).await;
                return;
            }
            for (key, reasoning) in [("thinking", true), ("content", false)] {
                if let Some(t) = v["message"][key].as_str().filter(|t| !t.is_empty()) {
                    if first.is_none() {
                        first = Some(Instant::now());
                        let _ = tx.send(Event::status(Phase::Generating)).await;
                    }
                    let ev = if reasoning {
                        Event::Reasoning { text: t.to_string() }
                    } else {
                        Event::Delta { text: t.to_string() }
                    };
                    if tx.send(ev).await.is_err() {
                        return;
                    }
                }
            }
            // Ollama liefert jeden Aufruf vollständig in einer Zeile, Argumente als Objekt.
            for c in v["message"]["tool_calls"].as_array().into_iter().flatten() {
                let f = &c["function"];
                let Some(name) = f["name"].as_str() else { continue };
                if first.is_none() {
                    first = Some(Instant::now());
                    let _ = tx.send(Event::status(Phase::Generating)).await;
                }
                let id = c["id"].as_str().map(str::to_owned).unwrap_or_else(|| format!("call_{n_calls}"));
                n_calls += 1;
                let arguments = match &f["arguments"] {
                    Value::String(s) => s.clone(),
                    Value::Null => "{}".into(),
                    a => a.to_string(),
                };
                let call = ToolCall { id, name: name.to_string(), arguments };
                if tx.send(Event::ToolCall { call }).await.is_err() {
                    return;
                }
            }
            if v["done"].as_bool() == Some(true) {
                let mut m = metrics(&v, start, first);
                if n_calls > 0 {
                    // Ollama meldet auch dann `stop`; einheitlich wie in der OpenAI-API.
                    m.stop_reason = Fact::known("tool_calls".into());
                }
                let _ = tx.send(Event::Done { metrics: m }).await;
                return;
            }
        }
    }
}

/// Verlauf im Format von Ollama: Argumente als Objekt, Ergebnisse mit
/// `tool_name` (Ollama kennt keine Aufruf-Kennungen im Verlauf).
fn ollama_messages(messages: &[ChatMessage]) -> Result<Vec<Value>, String> {
    messages
        .iter()
        .map(|m| {
            let mut v = json!({"role": role_name(m.role), "content": m.content});
            if !m.tool_calls.is_empty() {
                let calls = m
                    .tool_calls
                    .iter()
                    .map(|c| {
                        let args: Value = serde_json::from_str(&c.arguments)
                            .map_err(|e| format!("Argumente des Aufrufs {} ({}) sind kein gültiges JSON: {e}", c.id, c.name))?;
                        Ok(json!({"function": {"name": c.name, "arguments": args}}))
                    })
                    .collect::<Result<Vec<Value>, String>>()?;
                v["tool_calls"] = Value::Array(calls);
            }
            if let Some(id) = &m.tool_call_id {
                if let Some(name) = tool_name_for(messages, id) {
                    v["tool_name"] = json!(name);
                }
            }
            Ok(v)
        })
        .collect()
}

fn metrics(v: &Value, start: Instant, first: Option<Instant>) -> Metrics {
    let ns = |k: &str| v[k].as_u64().map(|n| n as f64 / 1e6);
    let mut m = Metrics::unknown("Ollama meldet den Wert nicht");
    m.total_ms = Fact::from_option(ns("total_duration"), "total_duration fehlt");
    m.load_ms = Fact::from_option(ns("load_duration"), "load_duration fehlt");
    m.time_to_first_token_ms = match first {
        Some(t) => Fact::known((t - start).as_secs_f64() * 1000.0),
        None => Fact::unknown("kein Token erzeugt"),
    };
    m.prompt_tokens = Fact::from_option(v["prompt_eval_count"].as_u64(), "prompt_eval_count fehlt (Prompt aus dem Cache?)");
    m.completion_tokens = Fact::from_option(v["eval_count"].as_u64(), "eval_count fehlt");
    let rate = |count: &str, dur: &str| match (v[count].as_u64(), v[dur].as_u64()) {
        (Some(c), Some(d)) if d > 0 => Some(c as f64 / (d as f64 / 1e9)),
        _ => None,
    };
    m.prompt_tokens_per_second = Fact::from_option(rate("prompt_eval_count", "prompt_eval_duration"), "nicht messbar");
    m.tokens_per_second = Fact::from_option(rate("eval_count", "eval_duration"), "nicht messbar");
    m.stop_reason = Fact::from_option(v["done_reason"].as_str().map(str::to_owned), "done_reason fehlt");
    m
}

#[cfg(test)]
mod tests {
    use super::{normalize_host, ollama_messages};
    use llmc_core::{ChatMessage, ToolCall};

    #[test]
    fn history_with_tools() {
        let call = ToolCall { id: "c1".into(), name: "wetter".into(), arguments: r#"{"ort":"Bonn"}"#.into() };
        let m = ollama_messages(&[ChatMessage::assistant_calls("", vec![call]), ChatMessage::tool_result("c1", "12 Grad")]).unwrap();
        assert_eq!(m[0]["tool_calls"][0]["function"]["arguments"]["ort"], "Bonn");
        assert_eq!(m[1]["tool_name"], "wetter");
        assert_eq!(m[1]["role"], "tool");
        // Ungültige Argumente werden nicht still repariert.
        let bad = ToolCall { id: "c2".into(), name: "f".into(), arguments: "{kaputt".into() };
        assert!(ollama_messages(&[ChatMessage::assistant_calls("", vec![bad])]).is_err());
    }

    #[test]
    fn host_normalization() {
        assert_eq!(normalize_host(""), "http://127.0.0.1:11434");
        assert_eq!(normalize_host("0.0.0.0"), "http://127.0.0.1:11434");
        assert_eq!(normalize_host("0.0.0.0:11500"), "http://127.0.0.1:11500");
        assert_eq!(normalize_host("https://gpu.local/"), "https://gpu.local:11434");
    }
}

/// Sampling-Felder in Ollamas `options` (Namen wie im Modelfile).
fn sampling_options(s: &Sampling) -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    let mut put = |k: &str, v: Option<Value>| {
        if let Some(v) = v {
            m.insert(k.into(), v);
        }
    };
    put("temperature", s.temperature.map(|x| json!(x)));
    put("top_p", s.top_p.map(|x| json!(x)));
    put("top_k", s.top_k.map(|x| json!(x)));
    put("min_p", s.min_p.map(|x| json!(x)));
    put("repeat_penalty", s.repeat_penalty.map(|x| json!(x)));
    put("repeat_last_n", s.repeat_last_n.map(|x| json!(x)));
    put("num_predict", s.max_tokens.map(|x| json!(x)));
    put("seed", s.seed.map(|x| json!(x)));
    put("stop", (!s.stop.is_empty()).then(|| json!(s.stop)));
    m
}

#[cfg(test)]
mod sampling_tests {
    use super::sampling_options;
    use llmc_core::Sampling;
    use serde_json::json;

    #[test]
    fn option_names() {
        let s = Sampling { top_k: Some(20), min_p: Some(0.1), repeat_penalty: Some(1.1), repeat_last_n: Some(32), max_tokens: Some(5), ..Default::default() };
        let m = sampling_options(&s);
        assert_eq!(m["top_k"], json!(20));
        assert_eq!(m["min_p"], json!(0.1f32));
        assert_eq!(m["repeat_penalty"], json!(1.1f32));
        assert_eq!(m["repeat_last_n"], json!(32));
        assert_eq!(m["num_predict"], json!(5));
        assert!(!m.contains_key("max_tokens"));
    }
}
