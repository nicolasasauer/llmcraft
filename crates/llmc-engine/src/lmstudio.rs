//! Adapter für einen laufenden LM-Studio-Server (REST-API v0).

use crate::sse::{base_metrics, pump_openai};
use crate::{http, Backend, BackendHealth, EmbedError, EmbedMetrics, EmbedRequest, Embeddings, ModelEntry, ModelState};
use async_trait::async_trait;
use llmc_core::{ChatRequest, Event, Fact, GpuMode, Phase, Role};
use serde_json::{json, Value};
use std::time::Instant;
use tokio::sync::mpsc;

pub struct LmStudio {
    base: String,
    http: reqwest::Client,
}

impl LmStudio {
    /// `LMSTUDIO_URL`, sonst `http://127.0.0.1:1234`.
    pub fn from_env() -> Self {
        let base = std::env::var("LMSTUDIO_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "http://127.0.0.1:1234".into());
        Self { base: base.trim_end_matches('/').to_string(), http: http() }
    }

    async fn raw_models(&self) -> Result<Vec<Value>, String> {
        let resp = self.http.get(format!("{}/api/v0/models", self.base)).send().await.map_err(crate::request_error)?;
        if !resp.status().is_success() {
            return Err(format!("/api/v0/models: HTTP {}", resp.status()));
        }
        let v: Value = resp.json().await.map_err(|e| e.to_string())?;
        Ok(v["data"].as_array().cloned().unwrap_or_default())
    }
}

#[async_trait]
impl Backend for LmStudio {
    fn id(&self) -> &'static str {
        "lmstudio"
    }

    async fn health(&self) -> BackendHealth {
        match self.raw_models().await {
            Ok(_) => BackendHealth {
                backend: "lmstudio",
                reachable: true,
                version: None,
                message: Some(self.base.clone()),
                hint: None,
            },
            Err(e) => BackendHealth {
                backend: "lmstudio",
                reachable: false,
                version: None,
                message: Some(format!("{}: {e}", self.base)),
                hint: Some("LM Studio starten und den Server aktivieren (`lms server start`)".into()),
            },
        }
    }

    async fn models(&self) -> Result<Vec<ModelEntry>, String> {
        Ok(self
            .raw_models()
            .await?
            .iter()
            .filter_map(|m| {
                let id = m["id"].as_str()?.to_string();
                let s = |k: &str, what: &str| {
                    Fact::from_option(m[k].as_str().map(str::to_owned), format!("LM Studio nennt {what} nicht"))
                };
                let caps: Option<Vec<&str>> = m["capabilities"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect());
                Some(ModelEntry {
                    backend: "lmstudio",
                    state: if m["state"].as_str() == Some("loaded") { ModelState::Loaded } else { ModelState::NotLoaded },
                    architecture: s("arch", "die Architektur"),
                    parameter_size: Fact::unsupported("LM Studio nennt die Parameterzahl nicht"),
                    quantization: s("quantization", "die Quantisierung"),
                    disk_bytes: Fact::unsupported("LM Studio nennt die Dateigröße nicht"),
                    vram_bytes: Fact::unsupported("LM Studio meldet die VRAM-Belegung nicht"),
                    context_length: Fact::from_option(
                        m["loaded_context_length"].as_u64().or(m["max_context_length"].as_u64()),
                        "LM Studio nennt die Kontextlänge nicht",
                    ),
                    thinking: Fact::unsupported("LM Studio meldet die Fähigkeit nicht"),
                    tools: match caps {
                        Some(c) => Fact::known(c.contains(&"tool_use")),
                        None => Fact::unsupported("LM Studio meldet keine Fähigkeiten"),
                    },
                    embedding: match m["type"].as_str() {
                        Some(t) => Fact::known_with_note(t == "embeddings", format!("LM Studio: Typ {t:?}")),
                        None => Fact::unsupported("LM Studio nennt den Typ nicht"),
                    },
                    path: None,
                    id,
                })
            })
            .collect())
    }

    async fn embed(&self, req: EmbedRequest) -> Result<Embeddings, EmbedError> {
        if req.load.context_length.is_some() || req.load.gpu != GpuMode::Auto {
            return Err(EmbedError::Unsupported("LM Studio übernimmt Kontextlänge und GPU-Anteil nur beim Laden –                         mit `lms load <modell> --context-length N` laden oder die Optionen weglassen"
                .into()));
        }
        let start = Instant::now();
        let info = self.raw_models().await?.into_iter().find(|m| m["id"].as_str() == Some(&req.model));
        let was_loaded = info.as_ref().is_some_and(|m| m["state"].as_str() == Some("loaded"));
        let body = json!({"model": req.model, "input": req.input});
        let resp = self
            .http
            .post(format!("{}/api/v0/embeddings", self.base))
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("LM Studio nicht erreichbar: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(crate::http_embed_error(status, format!("LM Studio: HTTP {status}: {text}")));
        }
        let v: Value = resp.json().await.map_err(|e| format!("LM Studio: Antwort nicht lesbar: {e}"))?;
        let (vectors, tokens) = crate::parse_openai_embeddings(&v, "LM Studio")?;
        let total = crate::ms_since(start);
        let mut m = EmbedMetrics::unknown("LM Studio meldet das nicht");
        m.total_ms = Fact::known_with_note(total, "gemessen am Client");
        m.load_ms = if was_loaded {
            Fact::known_with_note(0.0, "war schon geladen")
        } else {
            Fact::unsupported("LM Studio meldet die Ladezeit nicht (in der Gesamtzeit enthalten)")
        };
        m.prompt_tokens = Fact::from_option(tokens, "LM Studio zählt die Tokens nicht (meldet 0)");
        m.tokens_per_second = match tokens {
            Some(n) if was_loaded && total > 0.0 => Fact::known_with_note(n as f64 / (total / 1000.0), "aus der Gesamtzeit"),
            _ => Fact::unsupported("LM Studio meldet keine Rechenzeit"),
        };
        m.pooling = Fact::unsupported("LM Studio nennt das Pooling nicht");
        let dimensions = vectors.first().map(Vec::len).unwrap_or(0);
        Ok(Embeddings { vectors, dimensions, metrics: m, notes: Vec::new() })
    }

    async fn chat(&self, req: ChatRequest, tx: mpsc::Sender<Event>) {
        // Abgelehnt statt still ignoriert: LM Studio übernimmt Kontext und GPU
        // nur beim Laden, nicht pro Anfrage.
        if req.load.context_length.is_some() || req.load.gpu != GpuMode::Auto {
            let _ = tx
                .send(Event::Error {
                    message: "LM Studio übernimmt Kontextlänge und GPU-Anteil nur beim Laden – \
                              mit `lms load <modell> --context-length N` laden oder die Optionen weglassen"
                        .into(),
                })
                .await;
            return;
        }
        let start = Instant::now();
        let loaded = self
            .raw_models()
            .await
            .ok()
            .and_then(|l| l.into_iter().find(|m| m["id"].as_str() == Some(&req.model)))
            .is_some_and(|m| m["state"].as_str() == Some("loaded"));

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
        let mut body = json!({"model": req.model, "messages": messages, "stream": true});
        let s = &req.sampling;
        if let Some(t) = s.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(p) = s.top_p {
            body["top_p"] = json!(p);
        }
        if let Some(n) = s.max_tokens {
            body["max_tokens"] = json!(n);
        }
        if let Some(seed) = s.seed {
            body["seed"] = json!(seed);
        }
        if !s.stop.is_empty() {
            body["stop"] = json!(s.stop);
        }

        let resp = match self.http.post(format!("{}/api/v0/chat/completions", self.base)).json(&body).send().await {
            Ok(r) => r,
            Err(e) => {
                let _ = tx.send(Event::Error { message: format!("LM Studio nicht erreichbar: {e}") }).await;
                return;
            }
        };
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            let _ = tx.send(Event::Error { message: format!("LM Studio: HTTP {status}: {text}") }).await;
            return;
        }
        let _ = tx.send(Event::status(Phase::Accepted)).await;
        if loaded {
            let _ = tx.send(Event::status(Phase::ProcessingPrompt)).await;
        } else {
            let _ = tx.send(Event::status_note(Phase::LoadingModel, "LM Studio lädt das Modell bei Bedarf")).await;
        }

        let mut first = None;
        match pump_openai(resp, &tx, &mut first).await {
            Ok(tail) => {
                let mut m = base_metrics(start, first, &tail, "LM Studio");
                if let Some(st) = &tail.extra {
                    if let Some(tps) = st["tokens_per_second"].as_f64() {
                        m.tokens_per_second = Fact::known(tps);
                    }
                    if let Some(ttft) = st["time_to_first_token"].as_f64() {
                        m.time_to_first_token_ms = Fact::known(ttft * 1000.0);
                    }
                    if let Some(sr) = st["stop_reason"].as_str() {
                        m.stop_reason = Fact::known(sr.to_string());
                    }
                }
                m.load_ms = Fact::unsupported("LM Studio meldet die Ladezeit nicht");
                let _ = tx.send(Event::Done { metrics: m }).await;
            }
            Err(e) => {
                let _ = tx.send(Event::Error { message: e }).await;
            }
        }
    }
}
