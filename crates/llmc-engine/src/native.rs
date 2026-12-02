//! Die eigene Engine (`llmcraft`): GGUF-Modelle direkt im Prozess rechnen,
//! ohne llama.cpp, Ollama oder LM Studio.
//!
//! Mehrere Modelle können gleichzeitig geladen sein (siehe [`crate::pool`]):
//! je Modell eine Warteschlange, eine Haltedauer (`keep_alive`) und optional
//! angeheftet. Ein Modell bleibt geladen, solange derselbe Kontext gefragt
//! ist; Folgefragen nutzen den KV-Cache des gemeinsamen Verlaufsanfangs
//! weiter, sodass nur die neue Nachricht gerechnet werden muss.

use crate::local::{gguf_total_size, local_models};
use crate::pool::{Lease, Limits, Pool};
use crate::{Backend, BackendHealth, EmbedError, EmbedMetrics, EmbedRequest, Embeddings, LoadReport, ModelEntry, ModelState, DEFAULT_CONTEXT};
use async_trait::async_trait;
use llmc_core::{ChatRequest, Event, Fact, GpuMode, LoadOptions, Metrics, Phase, Role, Sampling, ToolCall, DEFAULT_KEEP_ALIVE_SECS};
use llmc_infer::{CallMsg, GenEvent, GenerateParams, Msg, SamplerConfig, Session, StopReason, Tool};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

/// Vorgabe für die Zahl gleichzeitig geladener Modelle.
const DEFAULT_MAX_MODELS: usize = 3;
/// Obergrenze für `LLMCRAFT_MAX_MODELS`.
const MAX_MODELS_LIMIT: usize = 16;

pub struct Native {
    /// Geladene Modelle; beim ersten Gebrauch angelegt, weil dafür der
    /// Arbeitsspeicher abgefragt und ein Hintergrund-Thread gestartet wird.
    pool: OnceLock<Arc<Pool<Session>>>,
    /// Beendet laufende und wartende Antworten (beim Herunterfahren).
    cancel: Arc<AtomicBool>,
}

/// Grenzen aus der Umgebung: `LLMCRAFT_MAX_MODELS` (Anzahl, Vorgabe 3,
/// höchstens 16) und `LLMCRAFT_MODEL_MEMORY` (GiB, Vorgabe drei Viertel des
/// Arbeitsspeichers; ist der unbekannt, gilt nur die Anzahl).
fn limits_from_env() -> Limits {
    let max_models = std::env::var("LLMCRAFT_MAX_MODELS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, MAX_MODELS_LIMIT))
        .unwrap_or(DEFAULT_MAX_MODELS);
    let max_bytes = match std::env::var("LLMCRAFT_MODEL_MEMORY").ok().and_then(|v| v.trim().parse::<f64>().ok()) {
        Some(gib) if gib > 0.0 => Some((gib * (1u64 << 30) as f64) as u64),
        _ => llmc_hw::memory().total_bytes.get().map(|t| t / 4 * 3),
    };
    Limits { max_models, max_bytes }
}

impl Native {
    pub fn new() -> Self {
        Self { pool: OnceLock::new(), cancel: Arc::new(AtomicBool::new(false)) }
    }

    fn pool(&self) -> &Arc<Pool<Session>> {
        self.pool
            .get_or_init(|| Pool::with_reaper(limits_from_env(), Duration::from_secs(DEFAULT_KEEP_ALIVE_SECS as u64)))
    }

    /// Was die Engine auf diesem Rechner nutzt.
    pub fn describe() -> String {
        format!("eigene Engine · CPU · {} Threads · Rechenkern {}", llmc_infer::threads(), llmc_infer::kernel().name())
    }

    /// Pfad der GGUF-Datei zu einer Modell-ID.
    async fn path_of(&self, model: &str) -> Result<PathBuf, String> {
        let list = tokio::task::spawn_blocking(|| local_models("llmcraft")).await.map_err(|e| e.to_string())?;
        list.into_iter()
            .find(|m| m.id.eq_ignore_ascii_case(model))
            .and_then(|m| m.path)
            .ok_or_else(|| format!("keine lokale GGUF-Datei {model:?}"))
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
        let loaded = self.pool.get().map(|p| p.snapshot(Instant::now())).unwrap_or_default();
        for m in list.iter_mut() {
            m.pinned = Fact::known(false);
            m.keep_alive_remaining_s = Fact::unknown("nicht geladen");
            let Some(info) = m.path.as_ref().and_then(|p| loaded.get(p)) else { continue };
            m.state = ModelState::Loaded;
            m.context_length = if info.context > 0 { Fact::known(info.context as u64) } else { Fact::unknown("lädt gerade") };
            m.vram_bytes = Fact::unsupported("die eigene Engine rechnet auf der CPU");
            m.pinned = Fact::known(info.pinned);
            m.keep_alive_remaining_s = match info.expires_in {
                Some(d) => Fact::known(d.as_secs()),
                None if info.pinned => Fact::unsupported("angeheftet, läuft nicht ab"),
                None => Fact::unknown(format!(
                    "rechnet gerade ({} warten); danach {} s",
                    info.queued,
                    info.keep_alive.as_secs()
                )),
            };
        }
        Ok(list)
    }

    async fn chat(&self, req: ChatRequest, tx: mpsc::Sender<Event>) {
        let start = Instant::now();
        if let Err(message) = req.load.check() {
            let _ = tx.send(Event::Error { message }).await;
            return;
        }
        let path = match self.path_of(&req.model).await {
            Ok(p) => p,
            Err(message) => {
                let _ = tx.send(Event::Error { message }).await;
                return;
            }
        };
        let pool = self.pool().clone();
        let tx2 = tx.clone();
        let cancel = self.cancel.clone();
        let result = tokio::task::spawn_blocking(move || run(&pool, &cancel, path, req, &tx2, start)).await;
        match result {
            Ok(Ok(())) => {}
            Ok(Err(message)) => {
                let _ = tx.send(Event::Error { message }).await;
            }
            Err(e) => {
                // Die Rechnung ist abgestürzt; der Pool hat das Modell
                // verworfen, die nächste Anfrage lädt sauber neu.
                let _ = tx.send(Event::Error { message: format!("Engine abgestürzt, Modell wurde entladen: {e}") }).await;
            }
        }
    }

    async fn embed(&self, req: EmbedRequest) -> Result<Embeddings, EmbedError> {
        let start = Instant::now();
        req.load.check().map_err(EmbedError::Unsupported)?;
        let path = self.path_of(&req.model).await?;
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

        let (pool, cancel) = (self.pool().clone(), self.cancel.clone());
        match tokio::task::spawn_blocking(move || embed_blocking(&pool, &cancel, path, req, start)).await {
            Ok(r) => r,
            // Der Pool hat das Modell verworfen, die nächste Anfrage lädt sauber neu.
            Err(e) => Err(format!("Engine abgestürzt, Modell wurde entladen: {e}").into()),
        }
    }

    async fn load(&self, model: &str, opts: &LoadOptions, pin: bool) -> Result<LoadReport, String> {
        opts.check()?;
        if opts.keep_alive == Some(0) && !pin {
            return Err("keep_alive 0 beim Vorwärmen würde das Modell sofort wieder entladen".into());
        }
        let path = self.path_of(model).await?;
        let (pool, cancel, opts) = (self.pool().clone(), self.cancel.clone(), opts.clone());
        tokio::task::spawn_blocking(move || {
            let start = Instant::now();
            let alive = || !cancel.load(Ordering::SeqCst);
            let mut notes = Vec::new();
            let mut lease = pool.acquire(&path, &mut |_| alive())?;
            if let Some(k) = opts.keep_alive {
                lease.set_keep_alive(Duration::from_secs(k as u64));
            }
            let ctx = opts.context_length.unwrap_or(DEFAULT_CONTEXT) as usize;
            let mut collect = |ev: Event| {
                if let Event::Status { note: Some(n), .. } = ev {
                    notes.push(n);
                }
                true
            };
            let reloaded = ensure_loaded(&mut lease, &path, ctx, opts.gpu, &mut collect, &alive)?;
            if pin {
                lease.pin();
            }
            let context = lease.model().map(|m| m.context as u64);
            drop(lease);
            Ok(LoadReport {
                load_ms: if reloaded {
                    Fact::known(start.elapsed().as_secs_f64() * 1000.0)
                } else {
                    Fact::known_with_note(0.0, "war schon geladen")
                },
                context_length: Fact::from_option(context, "nicht ermittelt"),
                notes,
            })
        })
        .await
        .map_err(|e| format!("Engine abgestürzt beim Laden: {e}"))?
    }

    async fn unload(&self, model: &str) -> Result<bool, String> {
        let path = self.path_of(model).await?;
        match self.pool.get() {
            Some(pool) => {
                let pool = pool.clone();
                tokio::task::spawn_blocking(move || pool.unload(&path)).await.map_err(|e| e.to_string())?
            }
            None => Ok(false),
        }
    }

    async fn set_pinned(&self, model: &str, pinned: bool) -> Result<(), String> {
        let path = self.path_of(model).await?;
        self.pool().set_pinned(&path, pinned)
    }

    async fn shutdown(&self) {
        // Laufende und wartende Antworten beenden, dann erst die Modelle
        // freigeben; sonst wartete das Beenden auf das Ende der Antworten.
        let Some(pool) = self.pool.get().cloned() else { return };
        self.cancel.store(true, Ordering::SeqCst);
        let cancel = self.cancel.clone();
        let _ = tokio::task::spawn_blocking(move || {
            pool.clear_when_idle();
            cancel.store(false, Ordering::SeqCst);
        })
        .await;
    }
}

/// Embeddings im Blocking-Thread: über den Pool anstellen, laden (falls
/// nötig), dann Text für Text rechnen. Ist das Modell schon geladen und keine
/// Kontextlänge verlangt, bleibt es, wie es ist.
fn embed_blocking(
    pool: &Arc<Pool<Session>>,
    cancel: &AtomicBool,
    path: PathBuf,
    req: EmbedRequest,
    start: Instant,
) -> Result<Embeddings, EmbedError> {
    let alive = || !cancel.load(Ordering::SeqCst);
    let mut lease = pool.acquire(&path, &mut |_| alive())?;
    if !alive() {
        return Err("abgebrochen: LLM Craft wird beendet".into());
    }
    if let Some(k) = req.load.keep_alive {
        lease.set_keep_alive(Duration::from_secs(k as u64));
    }
    let ctx = match (req.load.context_length, lease.model()) {
        (Some(c), _) => c as usize,
        (None, Some(m)) => m.requested_ctx,
        (None, None) => DEFAULT_CONTEXT as usize,
    };
    let mut notes = Vec::new();
    let mut collect = |ev: Event| {
        if let Event::Status { note: Some(n), .. } = ev {
            notes.push(n);
        }
        true
    };
    let load_start = Instant::now();
    let reloaded = ensure_loaded(&mut lease, &path, ctx, req.load.gpu, &mut collect, &alive)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    // Hinweise behalten (Kontext begrenzt, Verdrängung, GPU), den Ladeschritt selbst nicht.
    notes.retain(|n| !n.starts_with("lädt "));
    let session = &lease.model().expect("eben geladen").model;
    let pooling = session.pooling().map_err(EmbedError::Unsupported)?;

    let compute = Instant::now();
    let mut vectors = Vec::with_capacity(req.input.len());
    let mut tokens = 0u64;
    for (i, text) in req.input.iter().enumerate() {
        if !alive() {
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
    drop(lease);

    let mut m = EmbedMetrics::unknown("nicht gemessen");
    m.total_ms = Fact::known(start.elapsed().as_secs_f64() * 1000.0);
    m.load_ms = if reloaded { Fact::known(load_ms) } else { Fact::known_with_note(0.0, "war schon geladen") };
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

/// Lädt das Modell in die Spur, falls nötig, und verdrängt dabei andere.
/// Meldet Ladeschritte über `send`. `true`, wenn neu geladen wurde.
fn ensure_loaded(
    lease: &mut Lease<Session>,
    path: &Path,
    ctx: usize,
    gpu: GpuMode,
    send: &mut dyn FnMut(Event) -> bool,
    alive: &dyn Fn() -> bool,
) -> Result<bool, String> {
    if ctx == 0 {
        return Err("Kontextlänge 0 ist nicht möglich".into());
    }
    if lease.model().is_some_and(|m| m.requested_ctx == ctx) {
        return Ok(false);
    }
    let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    send(Event::status_note(Phase::LoadingModel, format!("lädt {} mit {ctx} Tokens Kontext", name(path))));
    let estimate = gguf_total_size(path);
    let mut evicted = Vec::new();
    let result = lease.ensure(ctx, estimate, &mut |gone| evicted.push(name(gone)), alive, || {
        let session = Session::load(path, ctx)?;
        let context = session.context();
        let bytes = estimate + session.cache_bytes() as u64;
        Ok((session, context, bytes))
    });
    for n in evicted {
        send(Event::status_note(Phase::LoadingModel, format!("{n} entladen, um Platz zu schaffen")));
    }
    let reloaded = result?;
    if reloaded {
        let session = &lease.model().expect("eben geladen").model;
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
        if gpu == GpuMode::Max {
            send(Event::status_note(Phase::LoadingModel, "GPU: die eigene Engine rechnet derzeit auf der CPU"));
        }
    }
    Ok(reloaded)
}

/// Läuft in einem Blocking-Thread: anstellen, laden (falls nötig), Prompt
/// rechnen, Tokens senden.
fn run(
    pool: &Arc<Pool<Session>>,
    cancel: &AtomicBool,
    path: PathBuf,
    req: ChatRequest,
    tx: &mpsc::Sender<Event>,
    start: Instant,
) -> Result<(), String> {
    let send = |ev: Event| tx.blocking_send(ev).is_ok();
    let alive = || !cancel.load(Ordering::SeqCst) && !tx.is_closed();
    let ctx = req.load.context_length.unwrap_or(DEFAULT_CONTEXT) as usize;

    let mut last_place = 0;
    let mut lease = pool.acquire(&path, &mut |place| {
        if place != last_place {
            last_place = place;
            send(Event::status_note(Phase::Queued, format!("Platz {place} in der Warteschlange dieses Modells")));
        }
        alive()
    })?;
    if cancel.load(Ordering::SeqCst) {
        return Err("abgebrochen: LLM Craft wird beendet".into());
    }
    if let Some(k) = req.load.keep_alive {
        lease.set_keep_alive(Duration::from_secs(k as u64));
    }

    let load_start = Instant::now();
    let reload = ensure_loaded(&mut lease, &path, ctx, req.load.gpu, &mut |ev| send(ev), &alive)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    let session = &mut lease.model().expect("eben geladen").model;

    send(Event::status(Phase::Accepted));
    send(Event::status_note(Phase::ProcessingPrompt, format!("Vorlage: {}", session.template.name())));

    let calls: Vec<Vec<CallMsg>> = req
        .messages
        .iter()
        .map(|m| m.tool_calls.iter().map(|c| CallMsg { name: c.name.clone(), arguments: c.arguments.clone() }).collect())
        .collect();
    let msgs: Vec<Msg> = req
        .messages
        .iter()
        .zip(&calls)
        .map(|(m, calls)| Msg {
            role: match m.role {
                Role::System => llmc_infer::Role::System,
                Role::User => llmc_infer::Role::User,
                Role::Assistant => llmc_infer::Role::Assistant,
                Role::Tool => llmc_infer::Role::Tool,
            },
            content: &m.content,
            tool_calls: calls,
        })
        .collect();
    let tools: Vec<Tool> = req
        .tools
        .iter()
        .map(|t| Tool { name: t.name.clone(), description: t.description.clone(), parameters: t.parameters.clone() })
        .collect();
    let s = &req.sampling;
    let params = GenerateParams {
        sampler: sampler_config(s),
        max_tokens: s.max_tokens.map(|n| n as usize),
        think: req.think,
        stop: s.stop.clone(),
        tools,
    };

    let gen_start = Instant::now();
    let mut first: Option<Instant> = None;
    let mut n_calls = 0usize;
    // Eindeutig über Anfragen hinweg, damit sich Kennungen im Verlauf nicht doppeln.
    let call_base = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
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
        GenEvent::ToolCall { name, arguments } => {
            first.get_or_insert_with(Instant::now);
            n_calls += 1;
            let call = ToolCall { id: format!("call_{call_base:x}_{n_calls}"), name, arguments };
            alive() && send(Event::ToolCall { call })
        }
    })?;
    // Modell sofort zurückgeben: die nächste Anfrage muss nicht auf das
    // Zusammenstellen der Messwerte warten.
    drop(lease);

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
    // Wie in der OpenAI-API: eine Antwort, die mit Tool-Aufrufen endet, hat den Grund `tool_calls`.
    m.stop_reason = Fact::known(if n_calls > 0 && stats.stop == StopReason::Stop {
        "tool_calls".to_string()
    } else {
        stats.stop.as_str().to_string()
    });
    send(Event::Done { metrics: m });
    Ok(())
}

/// Bildet die Sampling-Parameter auf den Sampler ab; fehlende Werte bleiben bei
/// den Vorgaben des Samplers (wie llama.cpp).
fn sampler_config(s: &Sampling) -> SamplerConfig {
    let d = SamplerConfig::default();
    SamplerConfig {
        temperature: s.temperature.unwrap_or(d.temperature),
        top_k: s.top_k.map_or(d.top_k, |k| k as usize),
        top_p: s.top_p.unwrap_or(d.top_p),
        min_p: s.min_p.unwrap_or(d.min_p),
        repeat_penalty: s.repeat_penalty.unwrap_or(d.repeat_penalty),
        repeat_last_n: s.repeat_last_n.map_or(d.repeat_last_n, |n| n as usize),
        seed: s.seed,
    }
}

#[cfg(test)]
mod sampling_tests {
    use super::sampler_config;
    use llmc_core::Sampling;

    #[test]
    fn maps_all_fields_and_keeps_defaults() {
        let d = sampler_config(&Sampling::default());
        assert_eq!((d.top_k, d.min_p, d.repeat_penalty, d.repeat_last_n), (40, 0.05, 1.0, 64));
        let c = sampler_config(&Sampling {
            temperature: Some(0.3),
            top_p: Some(0.9),
            top_k: Some(0),
            min_p: Some(0.1),
            repeat_penalty: Some(1.2),
            repeat_last_n: Some(128),
            seed: Some(7),
            ..Default::default()
        });
        assert_eq!((c.temperature, c.top_p, c.top_k, c.min_p), (0.3, 0.9, 0, 0.1));
        assert_eq!((c.repeat_penalty, c.repeat_last_n, c.seed), (1.2, 128, Some(7)));
    }
}
