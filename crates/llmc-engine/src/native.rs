//! Die eigene Engine (`llmcraft`): GGUF-Modelle direkt im Prozess rechnen,
//! ohne llama.cpp, Ollama oder LM Studio.
//!
//! Ein Modell bleibt geladen, solange dieselben Ladeoptionen gefragt sind.
//! Folgefragen nutzen den KV-Cache des gemeinsamen Verlaufsanfangs weiter,
//! sodass nur die neue Nachricht gerechnet werden muss.

use crate::local::local_models;
use crate::{Backend, BackendHealth, EmbedError, EmbedMetrics, EmbedRequest, Embeddings, ModelEntry, ModelState, DEFAULT_CONTEXT};
use async_trait::async_trait;
use llmc_core::{ChatRequest, Event, Fact, GpuMode, Metrics, Phase, Role};
use llmc_infer::{GenEvent, GenerateParams, Msg, SamplerConfig, Session};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;
use tokio::sync::mpsc;

struct Loaded {
    path: PathBuf,
    /// Der angefragte Kontext. Das Modell kann weniger hergeben (dann steht
    /// der wirkliche Wert in der Session); verglichen wird mit der Anfrage,
    /// sonst lüde jede Folgefrage das Modell neu.
    requested_ctx: usize,
    session: Session,
}

pub struct Native {
    loaded: Arc<Mutex<Option<Loaded>>>,
    /// Welche Datei mit welchem Kontext geladen ist; ohne auf eine laufende
    /// Antwort warten zu müssen.
    status: Arc<Mutex<Option<(PathBuf, usize)>>>,
    /// Beendet eine laufende Antwort (beim Herunterfahren).
    cancel: Arc<AtomicBool>,
}

/// Sperrt den Engine-Zustand. Ist ein früherer Lauf abgestürzt, wird das
/// Modell verworfen und frisch geladen, statt die Engine für immer zu sperren.
fn lock_loaded(m: &Mutex<Option<Loaded>>) -> MutexGuard<'_, Option<Loaded>> {
    m.lock().unwrap_or_else(|poisoned| {
        let mut g = poisoned.into_inner();
        *g = None;
        m.clear_poison();
        g
    })
}

impl Native {
    pub fn new() -> Self {
        Self { loaded: Arc::new(Mutex::new(None)), status: Arc::new(Mutex::new(None)), cancel: Arc::new(AtomicBool::new(false)) }
    }

    /// Was die Engine auf diesem Rechner nutzt.
    pub fn describe() -> String {
        format!("eigene Engine · CPU · {} Threads · Rechenkern {}", llmc_infer::threads(), llmc_infer::kernel().name())
    }
}

impl Default for Native {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Backend for Native {
    fn id(&self) -> &'static str {
        "llmcraft"
    }

    async fn health(&self) -> BackendHealth {
        BackendHealth {
            backend: "llmcraft",
            reachable: true,
            version: Some(env!("CARGO_PKG_VERSION").to_string()),
            message: Some(Self::describe()),
            hint: None,
        }
    }

    async fn models(&self) -> Result<Vec<ModelEntry>, String> {
        let mut list = tokio::task::spawn_blocking(|| local_models("llmcraft")).await.map_err(|e| e.to_string())?;
        if let Ok(guard) = self.status.lock() {
            if let Some((path, ctx)) = guard.as_ref() {
                for m in list.iter_mut().filter(|m| m.path.as_deref() == Some(path.as_path())) {
                    m.state = ModelState::Loaded;
                    m.context_length = Fact::known(*ctx as u64);
                    m.vram_bytes = Fact::unsupported("die eigene Engine rechnet auf der CPU");
                }
            }
        }
        Ok(list)
    }

    async fn chat(&self, req: ChatRequest, tx: mpsc::Sender<Event>) {
        let start = Instant::now();
        let entry = match self.models().await {
            Ok(list) => list.into_iter().find(|m| m.id.eq_ignore_ascii_case(&req.model)),
            Err(e) => {
                let _ = tx.send(Event::Error { message: e }).await;
                return;
            }
        };
        let Some(path) = entry.and_then(|e| e.path) else {
            let _ = tx.send(Event::Error { message: format!("keine lokale GGUF-Datei {:?}", req.model) }).await;
            return;
        };
        let loaded = self.loaded.clone();
        let status = self.status.clone();
        let tx2 = tx.clone();
        let cancel = self.cancel.clone();
        let status2 = status.clone();
        let result = tokio::task::spawn_blocking(move || run(&loaded, &status, &cancel, path, req, &tx2, start)).await;
        match result {
            Ok(Ok(())) => {}
            Ok(Err(message)) => {
                let _ = tx.send(Event::Error { message }).await;
            }
            Err(e) => {
                // Die Rechnung ist abgestürzt: Modell verwerfen, damit die
                // nächste Anfrage sauber neu lädt.
                *lock_loaded(&self.loaded) = None;
                *status2.lock().unwrap_or_else(|e| e.into_inner()) = None;
                let _ = tx.send(Event::Error { message: format!("Engine abgestürzt, Modell wurde entladen: {e}") }).await;
            }
        }
    }

    async fn embed(&self, req: EmbedRequest) -> Result<Embeddings, EmbedError> {
        let start = Instant::now();
        let path = self
            .models()
            .await?
            .into_iter()
            .find(|m| m.id.eq_ignore_ascii_case(&req.model))
            .and_then(|e| e.path)
            .ok_or_else(|| format!("keine lokale GGUF-Datei {:?}", req.model))?;
        // Vor dem Laden prüfen: Ein Chat-Modell oder ein Encoder soll nicht
        // erst Gigabytes laden, nur um dann abgelehnt zu werden.
        let p2 = path.clone();
        let header = tokio::task::spawn_blocking(move || llmc_gguf::read_header_from_file(&p2))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        llmc_infer::embed::pooling_from_header(&header).map_err(EmbedError::Unsupported)?;
        llmc_infer::check_support(&header).map_err(EmbedError::Unsupported)?;

        let (loaded, status, cancel) = (self.loaded.clone(), self.status.clone(), self.cancel.clone());
        let result = tokio::task::spawn_blocking(move || embed_blocking(&loaded, &status, &cancel, path, req, start)).await;
        match result {
            Ok(r) => r,
            Err(e) => {
                *lock_loaded(&self.loaded) = None;
                *self.status.lock().unwrap_or_else(|e| e.into_inner()) = None;
                Err(format!("Engine abgestürzt, Modell wurde entladen: {e}").into())
            }
        }
    }

    async fn shutdown(&self) {
        // Eine laufende Antwort beenden, dann erst das Modell freigeben;
        // sonst wartete das Beenden auf das Ende der Antwort.
        self.cancel.store(true, Ordering::SeqCst);
        let (loaded, status, cancel) = (self.loaded.clone(), self.status.clone(), self.cancel.clone());
        let _ = tokio::task::spawn_blocking(move || {
            *lock_loaded(&loaded) = None;
            *status.lock().unwrap_or_else(|e| e.into_inner()) = None;
            cancel.store(false, Ordering::SeqCst);
        })
        .await;
    }
}

/// Embeddings im Blocking-Thread: laden (falls nötig), dann Text für Text rechnen.
fn embed_blocking(
    loaded: &Mutex<Option<Loaded>>,
    status: &Mutex<Option<(PathBuf, usize)>>,
    cancel: &AtomicBool,
    path: PathBuf,
    req: EmbedRequest,
    start: Instant,
) -> Result<Embeddings, EmbedError> {
    let mut notes = Vec::new();
    if req.load.gpu == GpuMode::Max {
        notes.push("GPU: die eigene Engine rechnet derzeit auf der CPU".to_string());
    }
    let mut guard = lock_loaded(loaded);
    if cancel.load(Ordering::SeqCst) {
        return Err("abgebrochen: LLM Craft wird beendet".into());
    }
    // Ein schon geladenes Modell wird wiederverwendet, solange keine andere
    // Kontextlänge verlangt ist.
    let ctx = req.load.context_length.map(|c| c as usize);
    let reuse = matches!(guard.as_ref(), Some(l) if l.path == path && ctx.is_none_or(|c| c == l.requested_ctx));
    let load_start = Instant::now();
    if !reuse {
        let ctx = ctx.unwrap_or(DEFAULT_CONTEXT as usize);
        if ctx == 0 {
            return Err("Kontextlänge 0 ist nicht möglich".into());
        }
        *guard = None;
        *status.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let session = Session::load(&path, ctx)?;
        if session.context() < ctx {
            notes.push(format!("Kontext auf {} Tokens begrenzt (Trainingslänge des Modells)", session.context()));
        }
        *status.lock().unwrap_or_else(|e| e.into_inner()) = Some((path.clone(), session.context()));
        *guard = Some(Loaded { path: path.clone(), requested_ctx: ctx, session });
    }
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    let session = &guard.as_ref().expect("eben geladen").session;
    let pooling = session.pooling().map_err(EmbedError::Unsupported)?;

    let compute = Instant::now();
    let mut vectors = Vec::with_capacity(req.input.len());
    let mut tokens = 0u64;
    for (i, text) in req.input.iter().enumerate() {
        if cancel.load(Ordering::SeqCst) {
            return Err("abgebrochen: LLM Craft wird beendet".into());
        }
        // Fehler eines Textes (zu lang, leer) liegen an der Anfrage.
        let e = session
            .embed(text)
            .map_err(|e| EmbedError::Unsupported(if req.input.len() > 1 { format!("Text {}: {e}", i + 1) } else { e }))?;
        tokens += e.tokens as u64;
        vectors.push(e.vector);
    }
    let compute_ms = compute.elapsed().as_secs_f64() * 1000.0;

    let mut m = EmbedMetrics::unknown("nicht gemessen");
    m.total_ms = Fact::known(start.elapsed().as_secs_f64() * 1000.0);
    m.load_ms = if reuse { Fact::known_with_note(0.0, "war schon geladen") } else { Fact::known(load_ms) };
    m.prompt_tokens = Fact::known(tokens);
    m.tokens_per_second = if compute_ms > 0.0 {
        Fact::known(tokens as f64 / (compute_ms / 1000.0))
    } else {
        Fact::unknown("zu schnell zum Messen")
    };
    m.pooling = Fact::known_with_note(pooling.as_str().to_string(), "laut GGUF-Kopf");
    m.normalized = Fact::known_with_note(true, "L2-normiert");
    let dimensions = vectors.first().map(Vec::len).unwrap_or(0);
    Ok(Embeddings { vectors, dimensions, metrics: m, notes })
}

/// Läuft in einem Blocking-Thread: laden (falls nötig), Prompt rechnen, Tokens senden.
fn run(
    loaded: &Mutex<Option<Loaded>>,
    status: &Mutex<Option<(PathBuf, usize)>>,
    cancel: &AtomicBool,
    path: PathBuf,
    req: ChatRequest,
    tx: &mpsc::Sender<Event>,
    start: Instant,
) -> Result<(), String> {
    let send = |ev: Event| tx.blocking_send(ev).is_ok();
    let ctx = req.load.context_length.unwrap_or(DEFAULT_CONTEXT) as usize;
    if ctx == 0 {
        return Err("Kontextlänge 0 ist nicht möglich".into());
    }
    let mut guard = lock_loaded(loaded);
    if cancel.load(Ordering::SeqCst) {
        return Err("abgebrochen: LLM Craft wird beendet".into());
    }

    let load_start = Instant::now();
    let reload = !matches!(guard.as_ref(), Some(l) if l.path == path && l.requested_ctx == ctx);
    if reload {
        *guard = None; // altes Modell zuerst freigeben
        *status.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let mut note = format!("lädt {} mit {ctx} Tokens Kontext", path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default());
        if req.load.gpu == GpuMode::Max {
            note.push_str(" (GPU: die eigene Engine rechnet derzeit auf der CPU)");
        }
        send(Event::status_note(Phase::LoadingModel, note));
        let session = Session::load(&path, ctx)?;
        if session.context() < ctx {
            send(Event::status_note(
                Phase::LoadingModel,
                format!("Kontext auf {} Tokens begrenzt (Trainingslänge des Modells)", session.context()),
            ));
        }
        if let Some(pre) = &session.tokenizer.pre_unknown {
            send(Event::status_note(
                Phase::LoadingModel,
                format!("Hinweis: Vorzerlegung {pre:?} des Tokenizers ist unbekannt und wird wie GPT-2 behandelt; Antworten können leiden"),
            ));
        }
        *status.lock().unwrap_or_else(|e| e.into_inner()) = Some((path.clone(), session.context()));
        *guard = Some(Loaded { path: path.clone(), requested_ctx: ctx, session });
    }
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    let session = &mut guard.as_mut().expect("eben geladen").session;

    send(Event::status(Phase::Accepted));
    send(Event::status_note(Phase::ProcessingPrompt, format!("Vorlage: {}", session.template.name())));

    let msgs: Vec<Msg> = req
        .messages
        .iter()
        .map(|m| Msg {
            role: match m.role {
                Role::System => llmc_infer::Role::System,
                Role::User => llmc_infer::Role::User,
                Role::Assistant => llmc_infer::Role::Assistant,
            },
            content: &m.content,
        })
        .collect();
    let s = &req.sampling;
    let defaults = SamplerConfig::default();
    let params = GenerateParams {
        sampler: SamplerConfig {
            temperature: s.temperature.unwrap_or(defaults.temperature),
            top_p: s.top_p.unwrap_or(defaults.top_p),
            seed: s.seed,
            ..defaults
        },
        max_tokens: s.max_tokens.map(|n| n as usize),
        think: req.think,
        stop: s.stop.clone(),
    };

    let gen_start = Instant::now();
    let mut first: Option<Instant> = None;
    let alive = || !cancel.load(Ordering::SeqCst) && !tx.is_closed();
    let stats = session.chat(&msgs, &params, |ev| match ev {
        // Auch während des Prompts merken, wenn niemand mehr zuhört.
        GenEvent::Prompt { .. } => alive(),
        GenEvent::PromptDone => alive() && send(Event::status(Phase::Generating)),
        GenEvent::Reasoning(text) => {
            first.get_or_insert_with(Instant::now);
            alive() && send(Event::Reasoning { text })
        }
        GenEvent::Content(text) => {
            first.get_or_insert_with(Instant::now);
            alive() && send(Event::Delta { text })
        }
    })?;

    let mut m = Metrics::unknown("nicht gemessen");
    m.total_ms = Fact::known(start.elapsed().as_secs_f64() * 1000.0);
    m.load_ms = if reload { Fact::known(load_ms) } else { Fact::known_with_note(0.0, "war schon geladen") };
    m.time_to_first_token_ms = match first {
        Some(t) => Fact::known((t - gen_start).as_secs_f64() * 1000.0),
        None => Fact::unknown("kein Token erzeugt"),
    };
    m.prompt_tokens = Fact::known(stats.prompt_tokens as u64);
    m.completion_tokens = Fact::known(stats.completion_tokens as u64);
    let computed = stats.prompt_tokens - stats.reused_tokens;
    m.prompt_tokens_per_second = if stats.prompt_ms > 0.0 && computed > 0 {
        let v = computed as f64 / (stats.prompt_ms / 1000.0);
        if stats.reused_tokens > 0 {
            Fact::known_with_note(v, format!("{} Tokens aus dem Cache", stats.reused_tokens))
        } else {
            Fact::known(v)
        }
    } else {
        Fact::unknown("Prompt kam ganz aus dem Cache")
    };
    m.tokens_per_second = if stats.generate_ms > 0.0 && stats.completion_tokens > 0 {
        Fact::known(stats.completion_tokens as f64 / (stats.generate_ms / 1000.0))
    } else {
        Fact::unknown("keine Tokens erzeugt")
    };
    m.stop_reason = Fact::known(stats.stop.as_str().to_string());
    send(Event::Done { metrics: m });
    Ok(())
}
