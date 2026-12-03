//! Inferenz-Backends hinter einer Schnittstelle.
//!
//! * `llmcraft`: die eigene Engine ([`llmc_infer`]). Rechnet GGUF-Dateien im
//!   selben Prozess, ohne fremde Programme. Das ist das Haupt-Backend.
//! * `llamacpp`: optional, wenn ein `llama-server` vorhanden ist (z. B. für die GPU)
//! * `ollama`, `lmstudio`: optionale Adapter für schon laufende Server, damit
//!   man umsteigen kann, ohne Modelle neu herunterzuladen. Keines davon ist nötig.
//!
//! Modellnamen tragen das Backend als Präfix (`ollama/qwen3:8b`), weil zwei
//! Backends dieselbe ID haben können. Ohne Präfix wird aufgelöst, solange der
//! Name eindeutig ist.

mod llamacpp;
mod lmstudio;
mod local;
mod native;
mod ollama;
mod pool;
mod sse;

pub use llamacpp::LlamaCpp;
pub use local::gguf_total_size;
pub use native::Native;

/// Vorgabe, wenn keine Kontextlänge angegeben ist. Sonst nähme ein Backend die
/// Trainingslänge des Modells, oft 128k und mehr, und liefe in den Speicherrand.
pub const DEFAULT_CONTEXT: u32 = 8192;

/// Backend der eigenen Engine.
pub const NATIVE: &str = "llmcraft";

/// Alle lokalen GGUF-Modelle (wie die eigene Engine sie sieht).
pub fn local_models() -> Vec<ModelEntry> {
    local::local_models(NATIVE)
}
pub use lmstudio::LmStudio;
pub use ollama::Ollama;

use async_trait::async_trait;
use llmc_core::{ChatRequest, Event, Fact, LoadOptions};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::Duration;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Serialize)]
pub struct BackendHealth {
    pub backend: &'static str,
    pub reachable: bool,
    pub version: Option<String>,
    /// Grund, wenn nicht erreichbar, oder ein Hinweis.
    pub message: Option<String>,
    /// Was man tun kann, damit es läuft.
    pub hint: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelState {
    Loaded,
    NotLoaded,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelEntry {
    pub backend: &'static str,
    /// ID innerhalb des Backends.
    pub id: String,
    pub state: ModelState,
    pub architecture: Fact<String>,
    pub parameter_size: Fact<String>,
    pub quantization: Fact<String>,
    pub disk_bytes: Fact<u64>,
    /// Bei geladenen Modellen: belegter Grafikspeicher.
    pub vram_bytes: Fact<u64>,
    pub context_length: Fact<u64>,
    /// Bei geladenen Modellen: angeheftet (wird weder verdrängt noch läuft es ab).
    pub pinned: Fact<bool>,
    /// Bei geladenen Modellen: Sekunden bis zum Entladen, wenn keine Anfrage kommt.
    pub keep_alive_remaining_s: Fact<u64>,
    pub thinking: Fact<bool>,
    pub tools: Fact<bool>,
    /// Embedding-Modell (liefert Vektoren statt Text).
    pub embedding: Fact<bool>,
    /// Pfad der GGUF-Datei, wenn bekannt.
    pub path: Option<PathBuf>,
}

impl ModelEntry {
    pub fn full_name(&self) -> String {
        format!("{}/{}", self.backend, self.id)
    }
}

/// Anfrage nach Embeddings: ein Vektor je Text.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EmbedRequest {
    /// Modell-ID innerhalb des Backends (ohne Präfix).
    pub model: String,
    pub input: Vec<String>,
    pub load: LoadOptions,
}

/// Messwerte einer Embedding-Anfrage.
#[derive(Debug, Clone, Serialize)]
pub struct EmbedMetrics {
    pub total_ms: Fact<f64>,
    pub load_ms: Fact<f64>,
    /// Gerechnete Tokens aller Texte zusammen.
    pub prompt_tokens: Fact<u64>,
    pub tokens_per_second: Fact<f64>,
    /// Wie die Tokens zu einem Vektor wurden (`mean`, `cls`, `last`).
    pub pooling: Fact<String>,
    /// Haben alle Vektoren die Länge 1?
    pub normalized: Fact<bool>,
}

impl EmbedMetrics {
    pub fn unknown(note: &str) -> Self {
        Self {
            total_ms: Fact::unknown(note),
            load_ms: Fact::unknown(note),
            prompt_tokens: Fact::unknown(note),
            tokens_per_second: Fact::unknown(note),
            pooling: Fact::unknown(note),
            normalized: Fact::unknown(note),
        }
    }
}

/// Ergebnis: Vektoren in der Reihenfolge der Texte.
#[derive(Debug, Clone, Serialize)]
pub struct Embeddings {
    pub vectors: Vec<Vec<f32>>,
    pub dimensions: usize,
    pub metrics: EmbedMetrics,
    /// Hinweise, z. B. eine ignorierte GPU-Wahl.
    pub notes: Vec<String>,
}

/// Warum keine Embeddings kamen.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", content = "message", rename_all = "snake_case")]
pub enum EmbedError {
    /// Abgelehnt: Modell, Backend oder Anfrage passen nicht (z. B. kein
    /// Embedding-Modell, Encoder in der eigenen Engine, Text zu lang).
    Unsupported(String),
    /// Ein Fehler beim Rechnen oder in der Verbindung.
    Failed(String),
}

impl EmbedError {
    pub fn message(&self) -> &str {
        match self {
            EmbedError::Unsupported(m) | EmbedError::Failed(m) => m,
        }
    }
}

impl std::fmt::Display for EmbedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for EmbedError {}

impl From<String> for EmbedError {
    fn from(m: String) -> Self {
        EmbedError::Failed(m)
    }
}

impl From<&str> for EmbedError {
    fn from(m: &str) -> Self {
        EmbedError::Failed(m.to_string())
    }
}

/// HTTP-Fehler eines Adapters: 4xx heißt abgelehnt, sonst fehlgeschlagen.
pub(crate) fn http_embed_error(status: reqwest::StatusCode, message: String) -> EmbedError {
    if status.is_client_error() {
        EmbedError::Unsupported(message)
    } else {
        EmbedError::Failed(message)
    }
}

/// Haben alle Vektoren (fast genau) die Länge 1? Gemessen, nicht angenommen.
pub fn measure_normalized(vectors: &[Vec<f32>]) -> Fact<bool> {
    if vectors.is_empty() {
        return Fact::unknown("keine Vektoren");
    }
    let unit = vectors.iter().all(|v| {
        let len = v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        (len - 1.0).abs() < 1e-3
    });
    Fact::known_with_note(unit, "an den Vektoren gemessen")
}

#[async_trait]
pub trait Backend: Send + Sync {
    fn id(&self) -> &'static str;
    async fn health(&self) -> BackendHealth;
    async fn models(&self) -> Result<Vec<ModelEntry>, String>;
    /// Schickt Ereignisse in `tx`, endet mit `Done` oder `Error`.
    async fn chat(&self, req: ChatRequest, tx: mpsc::Sender<Event>);
    /// Ein Vektor je Text aus `req.input`. Backends, die das nicht können,
    /// lehnen mit Grund ab.
    async fn embed(&self, req: EmbedRequest) -> Result<Embeddings, EmbedError> {
        let _ = req;
        Err(EmbedError::Unsupported(format!("das Backend {} liefert keine Embeddings", self.id())))
    }
    /// Lädt ein Modell vor, ohne zu antworten (Vorwärmen). `pin` heftet es
    /// zusätzlich an.
    async fn load(&self, model: &str, opts: &LoadOptions, pin: bool) -> Result<LoadReport, String> {
        let _ = (model, opts, pin);
        Err(format!("{} kann Modelle nicht vorwärmen", self.id()))
    }
    /// Entlädt ein Modell. `Ok(false)`, wenn es nicht geladen war.
    async fn unload(&self, model: &str) -> Result<bool, String> {
        let _ = model;
        Err(format!("{} kann Modelle nicht gezielt entladen", self.id()))
    }
    /// Heftet ein geladenes Modell an oder löst es.
    async fn set_pinned(&self, model: &str, pinned: bool) -> Result<(), String> {
        let _ = (model, pinned);
        Err(format!("{} kennt kein Anheften", self.id()))
    }
    /// Gibt Ressourcen frei (z. B. beendet einen gestarteten Server).
    async fn shutdown(&self) {}
}

/// Ergebnis des Vorwärmens.
#[derive(Debug, Clone, Serialize)]
pub struct LoadReport {
    /// Ladezeit; 0 mit Hinweis, wenn das Modell schon geladen war.
    pub load_ms: Fact<f64>,
    pub context_length: Fact<u64>,
    /// Hinweise beim Laden (z. B. welches Modell dafür entladen wurde).
    pub notes: Vec<String>,
}

pub struct Engine {
    backends: Vec<Box<dyn Backend>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ListResult {
    pub models: Vec<ModelEntry>,
    /// Ein ausgefallenes Backend blockiert die Liste nicht.
    pub errors: Vec<(String, String)>,
}

impl Engine {
    pub fn with_defaults() -> Self {
        Self {
            backends: vec![
                Box::new(Native::new()),
                Box::new(LlamaCpp::from_env()),
                Box::new(Ollama::from_env()),
                Box::new(LmStudio::from_env()),
            ],
        }
    }

    pub fn backends(&self) -> impl Iterator<Item = &dyn Backend> {
        self.backends.iter().map(|b| b.as_ref())
    }

    pub async fn health(&self) -> Vec<BackendHealth> {
        futures_util::future::join_all(self.backends.iter().map(|b| b.health())).await
    }

    pub async fn list(&self) -> ListResult {
        let results = futures_util::future::join_all(self.backends.iter().map(|b| b.models())).await;
        let mut models = Vec::new();
        let mut errors = Vec::new();
        for (b, r) in self.backends.iter().zip(results) {
            match r {
                Ok(m) => models.extend(m),
                // Ein optionaler Server, der nicht läuft, ist kein Fehler.
                Err(e) if e == NOT_RUNNING => {}
                Err(e) => errors.push((b.id().to_string(), e)),
            }
        }
        ListResult { models, errors }
    }

    /// Löst `backend/id` oder einen eindeutigen Namen ohne Präfix auf.
    pub async fn resolve(&self, name: &str) -> Result<ModelEntry, String> {
        llmc_core::validate_model_name(name)?;
        let list = self.list().await;
        if let Some((prefix, rest)) = name.split_once('/') {
            // Alte Namen `llamacpp/…` laufen ohne llama-server über die eigene Engine.
            if prefix == "llamacpp" && !list.models.iter().any(|m| m.backend == "llamacpp") {
                if let Some(m) = list.models.iter().find(|m| m.backend == NATIVE && m.id.eq_ignore_ascii_case(rest)) {
                    return Ok(m.clone());
                }
            }
            if let Some(b) = self.backends.iter().find(|b| b.id() == prefix) {
                return list
                    .models
                    .into_iter()
                    .find(|m| m.backend == b.id() && m.id.eq_ignore_ascii_case(rest))
                    .ok_or_else(|| {
                        let err = list.errors.iter().find(|(id, _)| id == prefix).map(|(_, e)| format!(" ({e})"));
                        format!("{prefix} kennt kein Modell {rest:?}{}", err.unwrap_or_default())
                    });
            }
        }
        let exact: Vec<&ModelEntry> = list.models.iter().filter(|m| m.id.eq_ignore_ascii_case(name)).collect();
        let candidates = if exact.is_empty() {
            let needle = name.to_ascii_lowercase();
            list.models.iter().filter(|m| m.id.to_ascii_lowercase().contains(&needle)).collect()
        } else {
            exact
        };
        // Dieselbe Datei kann über mehrere Backends erreichbar sein; ohne
        // Präfix gewinnt die eigene Engine.
        let native: Vec<&&ModelEntry> = candidates.iter().filter(|m| m.backend == NATIVE).collect();
        let same_file = native.len() == 1
            && candidates.iter().all(|m| m.backend == NATIVE || (m.path.is_some() && m.path == native[0].path));
        if same_file {
            return Ok((**native[0]).clone());
        }
        match candidates.as_slice() {
            [one] => Ok((*one).clone()),
            [] => Err(format!("kein Modell passt zu {name:?} – `llmcraft-cli models` zeigt alle")),
            many => Err(format!(
                "{name:?} ist mehrdeutig: {}",
                many.iter().map(|m| m.full_name()).collect::<Vec<_>>().join(", ")
            )),
        }
    }

    fn backend(&self, id: &str) -> Option<&dyn Backend> {
        self.backends.iter().find(|b| b.id() == id).map(|b| b.as_ref())
    }

    fn backend_of(&self, model: &ModelEntry) -> Result<&dyn Backend, String> {
        self.backend(model.backend).ok_or_else(|| format!("unbekanntes Backend {}", model.backend))
    }

    /// Lädt ein Modell vor (Vorwärmen), optional angeheftet.
    pub async fn load(&self, model: &ModelEntry, opts: &LoadOptions, pin: bool) -> Result<LoadReport, String> {
        self.backend_of(model)?.load(&model.id, opts, pin).await
    }

    /// Entlädt ein Modell. `Ok(false)`, wenn es nicht geladen war.
    pub async fn unload(&self, model: &ModelEntry) -> Result<bool, String> {
        self.backend_of(model)?.unload(&model.id).await
    }

    /// Heftet ein geladenes Modell an oder löst es.
    pub async fn set_pinned(&self, model: &ModelEntry, pinned: bool) -> Result<(), String> {
        self.backend_of(model)?.set_pinned(&model.id, pinned).await
    }

    /// Startet eine Antwort. Bei 10 s Stille kommt ein `Heartbeat`.
    pub fn chat<'a>(&'a self, model: &ModelEntry, req: ChatRequest) -> impl futures_util::Stream<Item = Event> + 'a {
        let backend = self.backend(model.backend);
        let (tx, mut rx) = mpsc::channel::<Event>(256);
        let (out_tx, out_rx) = mpsc::channel::<Event>(256);
        let fut = async move {
            // Unsinnige Werte nicht erst ans Backend schicken.
            if let Err(message) = req.sampling.validate() {
                let _ = tx.send(Event::Error { message }).await;
                return;
            }
            match backend {
                Some(b) => {
                    let _ = tx.send(Event::status(llmc_core::Phase::Queued)).await;
                    b.chat(req, tx).await
                }
                None => {
                    let _ = tx.send(Event::Error { message: "unbekanntes Backend".into() }).await;
                }
            }
        };
        let pump = async move {
            loop {
                match tokio::time::timeout(Duration::from_secs(10), rx.recv()).await {
                    Ok(Some(ev)) => {
                        let end = matches!(ev, Event::Done { .. } | Event::Error { .. });
                        if out_tx.send(ev).await.is_err() || end {
                            break;
                        }
                    }
                    Ok(None) => break,
                    Err(_) => {
                        if out_tx.send(Event::Heartbeat).await.is_err() {
                            break;
                        }
                    }
                }
            }
        };
        let driver = async move {
            futures_util::join!(fut, pump);
        };
        // Treiber und Ausgabe zu einem Strom verbinden.
        futures_util::stream::select(
            futures_util::stream::once(driver).filter_map(|_| async { None }),
            tokio_stream_from(out_rx),
        )
    }

    /// Embeddings für `req.input` mit Modell `model`. Prüft, dass je Text
    /// genau ein Vektor gleicher Breite zurückkommt.
    pub async fn embed(&self, model: &ModelEntry, mut req: EmbedRequest) -> Result<Embeddings, EmbedError> {
        use EmbedError::Unsupported;
        if req.input.is_empty() {
            return Err(Unsupported("input ist leer: mindestens einen Text angeben".into()));
        }
        if req.input.len() > MAX_EMBED_INPUTS {
            return Err(Unsupported(format!("höchstens {MAX_EMBED_INPUTS} Texte je Anfrage")));
        }
        if req.input.iter().any(|t| t.is_empty()) {
            return Err(Unsupported("input enthält einen leeren Text".into()));
        }
        if model.embedding.get() == Some(&false) {
            return Err(Unsupported(format!(
                "{} ist kein Embedding-Modell{}",
                model.full_name(),
                model.embedding.note.as_ref().map(|n| format!(" ({n})")).unwrap_or_default()
            )));
        }
        let backend = self.backend(model.backend).ok_or("unbekanntes Backend")?;
        req.model = model.id.clone();
        let n = req.input.len();
        let mut out = backend.embed(req).await?;
        if out.vectors.len() != n {
            return Err(format!("{} lieferte {} Vektoren für {n} Texte", model.backend, out.vectors.len()).into());
        }
        let dim = out.vectors[0].len();
        if dim == 0 || out.vectors.iter().any(|v| v.len() != dim) {
            return Err(format!("{} lieferte Vektoren unterschiedlicher oder leerer Breite", model.backend).into());
        }
        out.dimensions = dim;
        if !out.metrics.normalized.is_known() {
            out.metrics.normalized = measure_normalized(&out.vectors);
        }
        Ok(out)
    }

    pub async fn shutdown(&self) {
        futures_util::future::join_all(self.backends.iter().map(|b| b.shutdown())).await;
    }
}

use futures_util::StreamExt;

fn tokio_stream_from(rx: mpsc::Receiver<Event>) -> impl futures_util::Stream<Item = Event> {
    futures_util::stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|e| (e, rx)) })
}

pub(crate) fn http() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .build()
        .expect("HTTP-Client")
}

/// Liest eine Antwort im OpenAI-Format (`data[].embedding`, `usage`): Vektoren
/// nach `index` geordnet und die Zahl der Tokens, falls genannt.
pub(crate) fn parse_openai_embeddings(v: &serde_json::Value, who: &str) -> Result<(Vec<Vec<f32>>, Option<u64>), String> {
    let data = v["data"].as_array().ok_or_else(|| format!("{who}: data fehlt in der Antwort"))?;
    let mut rows: Vec<(u64, Vec<f32>)> = Vec::with_capacity(data.len());
    for (i, d) in data.iter().enumerate() {
        let vec = d["embedding"]
            .as_array()
            .ok_or_else(|| format!("{who}: embedding ist keine Liste von Zahlen"))?
            .iter()
            .map(|x| x.as_f64().map(|f| f as f32))
            .collect::<Option<Vec<f32>>>()
            .ok_or_else(|| format!("{who}: Vektor enthält keine Zahl"))?;
        rows.push((d["index"].as_u64().unwrap_or(i as u64), vec));
    }
    rows.sort_by_key(|r| r.0);
    if rows.iter().enumerate().any(|(i, r)| r.0 != i as u64) {
        return Err(format!("{who}: Vektoren mit lückenhaftem index"));
    }
    // 0 Tokens für vorhandene Texte ist kein Messwert (LM Studio meldet das so).
    let tokens = v["usage"]["prompt_tokens"].as_u64().filter(|&n| n > 0 || rows.is_empty());
    Ok((rows.into_iter().map(|r| r.1).collect(), tokens))
}

/// Höchstens so viele Texte je Embedding-Anfrage.
pub const MAX_EMBED_INPUTS: usize = 2048;

/// Antwort eines Adapters, dessen Server gar nicht läuft. Für optionale
/// Backends ist das kein Fehler, nur ein Zustand.
pub(crate) const NOT_RUNNING: &str = "läuft nicht";

pub(crate) fn request_error(e: reqwest::Error) -> String {
    if e.is_connect() {
        NOT_RUNNING.to_string()
    } else {
        e.to_string()
    }
}

/// Millisekunden seit `start`.
pub(crate) fn ms_since(start: std::time::Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests {
    use super::{measure_normalized, parse_openai_embeddings};
    use serde_json::json;

    #[test]
    fn reads_openai_embeddings_in_index_order() {
        let v = json!({"data": [{"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]}],
                       "usage": {"prompt_tokens": 5, "total_tokens": 5}});
        let (vecs, tokens) = parse_openai_embeddings(&v, "x").unwrap();
        assert_eq!(vecs, vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
        assert_eq!(tokens, Some(5));
        let zero = json!({"data": [{"embedding": [1.0]}], "usage": {"prompt_tokens": 0}});
        assert_eq!(parse_openai_embeddings(&zero, "x").unwrap().1, None, "0 Tokens ist kein Messwert");
        let gap = json!({"data": [{"index": 0, "embedding": [1.0]}, {"index": 2, "embedding": [1.0]}]});
        assert!(parse_openai_embeddings(&gap, "x").unwrap_err().contains("index"));
        assert!(parse_openai_embeddings(&json!({"data": [{"embedding": "AAAA"}]}), "x").is_err());
    }

    #[test]
    fn normalization_is_measured() {
        assert_eq!(measure_normalized(&[vec![0.6, 0.8]]).get(), Some(&true));
        assert_eq!(measure_normalized(&[vec![0.6, 0.8], vec![3.0, 4.0]]).get(), Some(&false));
        assert!(!measure_normalized(&[]).is_known());
    }
}
