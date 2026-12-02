//! Adapter für einen laufenden Ollama-Server.

use crate::sse::{role_name, Lines};
use crate::{http, Backend, BackendHealth, EmbedError, EmbedMetrics, EmbedRequest, Embeddings, LoadReport, ModelEntry, ModelState};
use async_trait::async_trait;
use llmc_core::{
    tool_name_for, ChatMessage, ChatRequest, Event, Fact, GpuMode, LoadOptions, Metrics, Phase, Sampling, ToolCall, ToolDef,
    DEFAULT_KEEP_ALIVE_SECS,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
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

    /// `/api/generate` ohne Prompt: lädt das Modell bzw. setzt nur die
    /// Haltedauer (`keep_alive`: Sekunden, `-1` = für immer, `0` = entladen).
    async fn residency(&self, model: &str, keep_alive: i64, opts: Option<&LoadOptions>) -> Result<Value, String> {
        let mut body = json!({"model": model, "keep_alive": keep_alive, "stream": false});
        if let Some(o) = opts {
            let mut options = serde_json::Map::new();
            load_options(o, &mut options);
            body["options"] = Value::Object(options);
        }
        let resp = self
            .http
            .post(format!("{}/api/generate", self.base))
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Ollama nicht erreichbar: {e}"))?;
        let status = resp.status();
        let v: Value = resp.json().await.unwrap_or(Value::Null);
        if !status.is_success() {
            return Err(format!("Ollama: HTTP {status}: {}", v["error"].as_str().unwrap_or("ohne Grund")));
        }
        Ok(v)
    }
}

/// Ladeoptionen als Ollama-`options`.
fn load_options(o: &LoadOptions, options: &mut serde_json::Map<String, Value>) {
    if let Some(c) = o.context_length {
        options.insert("num_ctx".into(), json!(c));
    }
    match o.gpu {
        GpuMode::Auto => {}
        GpuMode::Max => {
            options.insert("num_gpu".into(), json!(999));
        }
        GpuMode::Off => {
            options.insert("num_gpu".into(), json!(0));
        }
    }
}

/// Liest einen RFC-3339-Zeitpunkt (`2024-06-04T14:38:31.83753-07:00`) als
/// Unix-Sekunden. Bruchteile werden abgeschnitten.
fn rfc3339_unix(t: &str) -> Option<i64> {
    let num = |s: &str| s.parse::<i64>().ok();
    let (date, rest) = t.split_once('T')?;
    let mut d = date.split('-');
    let (y, mo, day) = (num(d.next()?)?, num(d.next()?)?, num(d.next()?)?);
    let (h, mi, sec) = (num(rest.get(0..2)?)?, num(rest.get(3..5)?)?, num(rest.get(6..8)?)?);
    let zone = rest.get(8..)?.trim_start_matches(|c: char| c == '.' || c.is_ascii_digit());
    let offset = match zone {
        "Z" | "z" => 0,
        z if z.len() == 6 => {
            let sign = if z.starts_with('-') { -1 } else { 1 };
            sign * (num(&z[1..3])? * 3600 + num(&z[4..6])? * 60)
        }
        _ => return None,
    };
    // Tage seit 1970 (Verfahren von Howard Hinnant).
    let y = if mo <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * ((mo + 9) % 12) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86_400 + h * 3600 + mi * 60 + sec - offset)
}

/// Anheften und Restlaufzeit aus `expires_at` von `/api/ps`. Ollama kennt
/// kein eigenes Anheften; `keep_alive: -1` legt den Ablauf weit in die Zukunft.
fn residency_facts(ps: Option<&Value>) -> (Fact<bool>, Fact<u64>) {
    let Some(p) = ps else { return (Fact::known(false), Fact::unknown("nicht geladen")) };
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    match p["expires_at"].as_str().and_then(rfc3339_unix) {
        // Mehr als ein Jahr: so setzt Ollama "für immer".
        Some(t) if t - now > 365 * 86_400 => {
            (Fact::known_with_note(true, "aus expires_at abgeleitet"), Fact::unsupported("angeheftet, läuft nicht ab"))
        }
        Some(t) => (Fact::known_with_note(false, "aus expires_at abgeleitet"), Fact::known((t - now).max(0) as u64)),
        None => (Fact::unknown("expires_at fehlt"), Fact::unknown("expires_at fehlt oder ist unlesbar")),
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
                    pinned: residency_facts(ps).0,
                    keep_alive_remaining_s: residency_facts(ps).1,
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
        let mut body = json!({"model": req.model, "input": req.input, "truncate": false, "options": options});
        if let Some(k) = req.load.keep_alive {
            body["keep_alive"] = json!(k);
        }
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

    async fn load(&self, model: &str, opts: &LoadOptions, pin: bool) -> Result<LoadReport, String> {
        opts.check()?;
        let keep_alive = match (pin, opts.keep_alive) {
            (true, _) => -1,
            (false, Some(0)) => return Err("keep_alive 0 beim Vorwärmen würde das Modell sofort wieder entladen".into()),
            (false, k) => k.unwrap_or(DEFAULT_KEEP_ALIVE_SECS) as i64,
        };
        let was_loaded = self.loaded().await?.contains_key(model);
        let v = self.residency(model, keep_alive, Some(opts)).await?;
        let ctx = self.loaded().await.ok().and_then(|l| l.get(model).and_then(|p| p["context_length"].as_u64()));
        let notes = if pin { vec!["in Ollama mit keep_alive -1 angeheftet".to_string()] } else { Vec::new() };
        Ok(LoadReport {
            load_ms: match v["load_duration"].as_u64() {
                _ if was_loaded => Fact::known_with_note(0.0, "war schon geladen"),
                Some(ns) => Fact::known(ns as f64 / 1e6),
                None => Fact::unknown("Ollama meldet load_duration nicht"),
            },
            context_length: Fact::from_option(ctx, "Ollama nennt die Kontextlänge hier nicht"),
            notes,
        })
    }

    async fn unload(&self, model: &str) -> Result<bool, String> {
        if !self.loaded().await?.contains_key(model) {
            return Ok(false);
        }
        self.residency(model, 0, None).await?;
        Ok(true)
    }

    async fn set_pinned(&self, model: &str, pinned: bool) -> Result<(), String> {
        if !self.loaded().await?.contains_key(model) {
            return Err("das Modell ist in Ollama nicht geladen; erst mit models.load laden (dort geht auch pin: true)".into());
        }
        // Ollama kennt kein Lösen: die Haltedauer geht auf die Vorgabe zurück.
        let keep_alive = if pinned { -1 } else { DEFAULT_KEEP_ALIVE_SECS as i64 };
        self.residency(model, keep_alive, None).await.map(|_| ())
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
        load_options(&req.load, &mut options);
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
        if let Some(k) = req.load.keep_alive {
            body["keep_alive"] = json!(k);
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
    use super::{normalize_host, ollama_messages, parse_embed, rfc3339_unix};
    use llmc_core::{ChatMessage, ToolCall};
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
    fn reads_expires_at() {
        assert_eq!(rfc3339_unix("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(rfc3339_unix("2024-06-04T14:38:31.83753-07:00"), Some(1_717_537_111));
        assert_eq!(rfc3339_unix("2000-03-01T00:00:00+01:00"), Some(951_865_200));
        assert_eq!(rfc3339_unix("gestern"), None);
    }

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
