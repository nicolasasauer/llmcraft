//! Adapter für einen laufenden Ollama-Server.

use crate::sse::Lines;
use crate::{http, Backend, BackendHealth, LoadReport, ModelEntry, ModelState};
use async_trait::async_trait;
use llmc_core::{ChatRequest, Event, Fact, GpuMode, LoadOptions, Metrics, Phase, Role, DEFAULT_KEEP_ALIVE_SECS};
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
                    path: None,
                    id: name,
                })
            })
            .collect())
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
        load_options(&req.load, &mut options);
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
        if let Some(k) = req.load.keep_alive {
            body["keep_alive"] = json!(k);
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
    use super::{normalize_host, rfc3339_unix};

    #[test]
    fn reads_expires_at() {
        assert_eq!(rfc3339_unix("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(rfc3339_unix("2024-06-04T14:38:31.83753-07:00"), Some(1_717_537_111));
        assert_eq!(rfc3339_unix("2000-03-01T00:00:00+01:00"), Some(951_865_200));
        assert_eq!(rfc3339_unix("gestern"), None);
    }

    #[test]
    fn host_normalization() {
        assert_eq!(normalize_host(""), "http://127.0.0.1:11434");
        assert_eq!(normalize_host("0.0.0.0"), "http://127.0.0.1:11434");
        assert_eq!(normalize_host("0.0.0.0:11500"), "http://127.0.0.1:11500");
        assert_eq!(normalize_host("https://gpu.local/"), "https://gpu.local:11434");
    }
}
