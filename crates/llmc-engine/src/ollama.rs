//! Adapter für einen laufenden Ollama-Server.

use crate::sse::Lines;
use crate::{http, Backend, BackendHealth, EmbedError, EmbedMetrics, EmbedRequest, Embeddings, ModelEntry, ModelState};
use async_trait::async_trait;
use llmc_core::{ChatRequest, Event, Fact, GpuMode, Metrics, Phase, Role};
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

/// Fehlertext aus einer Ollama-Antwort (`{"error": "…"}`), sonst der Rohtext.
fn ollama_error(text: &str) -> String {
    serde_json::from_str::<Value>(text)
        .ok()
        .and_then(|v| v["error"].as_str().map(str::to_owned))
        .unwrap_or_else(|| text.to_string())
}

/// Liest die Antwort von `/api/embed` (Zeiten in Nanosekunden).
fn parse_embed(v: &Value, was_loaded: bool, start: Instant) -> Result<Embeddings, String> {
    let vectors: Vec<Vec<f32>> = v["embeddings"]
        .as_array()
        .ok_or("Ollama: embeddings fehlt in der Antwort")?
        .iter()
        .map(|e| {
            e.as_array()
                .ok_or("Ollama: Vektor ist keine Liste")?
                .iter()
                .map(|x| x.as_f64().map(|f| f as f32).ok_or("Ollama: Vektor enthält keine Zahl"))
                .collect::<Result<Vec<f32>, _>>()
        })
        .collect::<Result<_, _>>()?;
    let ns = |k: &str| v[k].as_u64().map(|n| n as f64 / 1e6);
    let mut m = EmbedMetrics::unknown("Ollama meldet das nicht");
    m.total_ms = Fact::known(ns("total_duration").unwrap_or_else(|| crate::ms_since(start)));
    m.load_ms = match ns("load_duration") {
        Some(l) if was_loaded => Fact::known_with_note(l, "war schon geladen"),
        Some(l) => Fact::known(l),
        None => Fact::unsupported("Ollama meldet die Ladezeit nicht"),
    };
    m.prompt_tokens = Fact::from_option(v["prompt_eval_count"].as_u64(), "Ollama meldet die Tokenzahl nicht");
    m.tokens_per_second = match (v["prompt_eval_count"].as_u64(), ns("total_duration"), ns("load_duration")) {
        (Some(n), Some(t), Some(l)) if t > l => Fact::known_with_note(n as f64 / ((t - l) / 1000.0), "Gesamtzeit ohne Laden"),
        _ => Fact::unsupported("Ollama meldet keine Rechenzeit"),
    };
    m.pooling = Fact::unsupported("Ollama nennt das Pooling nicht");
    let dimensions = vectors.first().map(Vec::len).unwrap_or(0);
    Ok(Embeddings { vectors, dimensions, metrics: m, notes: Vec::new() })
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
                    embedding: cap("embedding"),
                    path: None,
                    id: name,
                })
            })
            .collect())
    }

    async fn embed(&self, req: EmbedRequest) -> Result<Embeddings, EmbedError> {
        let start = Instant::now();
        let was_loaded = self.loaded().await.unwrap_or_default().contains_key(&req.model);
        let mut options = serde_json::Map::new();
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
        // `truncate: false`: Ein zu langer Text wird abgelehnt statt still gekürzt.
        let body = json!({"model": req.model, "input": req.input, "truncate": false, "options": options});
        let resp = self
            .http
            .post(format!("{}/api/embed", self.base))
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Ollama nicht erreichbar: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(crate::http_embed_error(status, format!("Ollama: HTTP {status}: {}", ollama_error(&text))));
        }
        let v: Value = resp.json().await.map_err(|e| format!("Ollama: Antwort nicht lesbar: {e}"))?;
        Ok(parse_embed(&v, was_loaded, start)?)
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

        let mut options = serde_json::Map::new();
        let s = &req.sampling;
        if let Some(t) = s.temperature {
            options.insert("temperature".into(), json!(t));
        }
        if let Some(p) = s.top_p {
            options.insert("top_p".into(), json!(p));
        }
        if let Some(n) = s.max_tokens {
            options.insert("num_predict".into(), json!(n));
        }
        if let Some(seed) = s.seed {
            options.insert("seed".into(), json!(seed));
        }
        if !s.stop.is_empty() {
            options.insert("stop".into(), json!(s.stop));
        }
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
        let messages: Vec<Value> = req
            .messages
            .iter()
            .map(|m| {
                let role = match m.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                };
                json!({"role": role, "content": m.content})
            })
            .collect();
        let mut body = json!({"model": req.model, "messages": messages, "stream": true, "options": options});
        if let Some(t) = think {
            body["think"] = json!(t);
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
            if v["done"].as_bool() == Some(true) {
                let _ = tx.send(Event::Done { metrics: metrics(&v, start, first) }).await;
                return;
            }
        }
    }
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
    use super::{normalize_host, parse_embed};
    use serde_json::json;

    #[test]
    fn reads_embed_answers() {
        let v = json!({"model": "m", "embeddings": [[0.6, 0.8], [1.0, 0.0]], "total_duration": 30_000_000u64,
                       "load_duration": 10_000_000u64, "prompt_eval_count": 8});
        let e = parse_embed(&v, false, std::time::Instant::now()).unwrap();
        assert_eq!(e.vectors, vec![vec![0.6, 0.8], vec![1.0, 0.0]]);
        assert_eq!(e.metrics.total_ms.get(), Some(&30.0));
        assert_eq!(e.metrics.load_ms.get(), Some(&10.0));
        assert_eq!(e.metrics.prompt_tokens.get(), Some(&8));
        assert_eq!(e.metrics.tokens_per_second.get(), Some(&400.0));
        assert!(parse_embed(&json!({"embeddings": [["x"]]}), true, std::time::Instant::now()).is_err());
        assert!(parse_embed(&json!({}), true, std::time::Instant::now()).is_err());
    }

    #[test]
    fn host_normalization() {
        assert_eq!(normalize_host(""), "http://127.0.0.1:11434");
        assert_eq!(normalize_host("0.0.0.0"), "http://127.0.0.1:11434");
        assert_eq!(normalize_host("0.0.0.0:11500"), "http://127.0.0.1:11500");
        assert_eq!(normalize_host("https://gpu.local/"), "https://gpu.local:11434");
    }
}
