//! Optional: GGUF-Dateien mit einem vorhandenen `llama-server` als Unterprozess
//! rechnen (z. B. für GPU-Beschleunigung, solange die eigene Engine nur die
//! CPU nutzt). Ohne `llama-server` bleibt dieses Backend still; die Modelle
//! zeigt dann die eigene Engine (`llmcraft`).
//!
//! Der Server bleibt für Folgefragen mit denselben Ladeoptionen am Leben und
//! wird beim Beenden gestoppt.
//!
//! Bewusst genau **ein** `llama-server`: Dieses Backend ist für die GPU da,
//! und zwei Server teilten sich den Grafikspeicher ohne voneinander zu
//! wissen. Ein anderes Modell ersetzt das laufende. Vorwärmen und Entladen
//! gehen, eine Haltedauer (`keep_alive`) und Anheften nicht: sie werden mit
//! Grund abgelehnt. Mehrere Modelle gleichzeitig hält die eigene Engine.

use crate::sse::{base_metrics, openai_messages, openai_tools, pump_openai};
use crate::local::local_models;
use crate::{http, Backend, BackendHealth, EmbedError, EmbedMetrics, EmbedRequest, Embeddings, LoadReport, ModelEntry, ModelState, DEFAULT_CONTEXT};
use async_trait::async_trait;
use llmc_core::{paths, ChatRequest, Event, Fact, GpuMode, LoadOptions, Phase, Sampling};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, Mutex};

const LOAD_TIMEOUT: Duration = Duration::from_secs(600);

const NO_KEEP_ALIVE: &str = "llamacpp hält genau einen llama-server ohne Haltedauer; keep_alive weglassen \
                             oder die eigene Engine (llmcraft/…) nutzen";
const NO_PIN: &str = "llamacpp hält genau einen llama-server; Anheften gibt es nur in der eigenen Engine (llmcraft/…)";

struct Running {
    path: PathBuf,
    ctx: u32,
    gpu: GpuMode,
    /// Im Embedding-Modus gestartet (`--embeddings`).
    embedding: bool,
    port: u16,
    child: Child,
}

pub struct LlamaCpp {
    binary: Option<PathBuf>,
    binary_note: String,
    http: reqwest::Client,
    running: Mutex<Option<Running>>,
}

impl LlamaCpp {
    pub fn from_env() -> Self {
        let (binary, binary_note) = find_binary();
        Self { binary, binary_note, http: http(), running: Mutex::new(None) }
    }

    pub fn binary(&self) -> Option<&Path> {
        self.binary.as_deref()
    }

    /// Startet (oder behält) einen Server für diese Datei. `embedding` startet
    /// ihn mit `--embeddings`; Pooling kommt dann aus dem GGUF-Kopf.
    async fn ensure_server(
        &self,
        path: &Path,
        ctx: u32,
        gpu: GpuMode,
        embedding: bool,
        tx: &mpsc::Sender<Event>,
    ) -> Result<u16, String> {
        let mut guard = self.running.lock().await;
        if let Some(r) = guard.as_mut() {
            let alive = matches!(r.child.try_wait(), Ok(None));
            if alive && r.path == path && r.ctx == ctx && r.gpu == gpu && r.embedding == embedding {
                return Ok(r.port);
            }
            let _ = r.child.kill().await;
            *guard = None;
        }
        let Some(bin) = &self.binary else {
            return Err(format!("llama-server nicht gefunden: {}", self.binary_note));
        };

        let _ = tx.send(Event::status_note(Phase::LoadingModel, format!("starte llama-server mit {ctx} Tokens Kontext"))).await;
        let port = free_port().map_err(|e| format!("kein freier Port: {e}"))?;
        let mut cmd = Command::new(bin);
        cmd.arg("-m")
            .arg(path)
            .args(["--host", "127.0.0.1", "--port", &port.to_string(), "-c", &ctx.to_string(), "--jinja"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if embedding {
            // Ein Text muss in einem Schritt durchs Modell (bei Encodern Pflicht):
            // Stapelgrößen auf die Kontextlänge.
            cmd.args(["--embeddings", "-b", &ctx.to_string(), "-ub", &ctx.to_string()]);
        }
        match gpu {
            GpuMode::Auto => {}
            GpuMode::Max => {
                cmd.args(["-ngl", "999"]);
            }
            GpuMode::Off => {
                cmd.args(["-ngl", "0"]);
            }
        }
        let mut child = cmd.spawn().map_err(|e| format!("{} lässt sich nicht starten: {e}", bin.display()))?;

        // Die letzten Logzeilen behalten, um bei einem Abbruch den Grund zu nennen.
        let log = Arc::new(StdMutex::new(VecDeque::with_capacity(40)));
        for stream in [child.stderr.take().map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>),
                       child.stdout.take().map(|s| Box::new(s) as Box<dyn tokio::io::AsyncRead + Unpin + Send>)]
            .into_iter()
            .flatten()
        {
            let log = log.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stream).lines();
                while let Ok(Some(l)) = lines.next_line().await {
                    let mut q = log.lock().unwrap();
                    if q.len() == 40 {
                        q.pop_front();
                    }
                    q.push_back(l);
                }
            });
        }

        let health = format!("http://127.0.0.1:{port}/health");
        let started = Instant::now();
        loop {
            if let Ok(Some(status)) = child.try_wait() {
                let tail: Vec<String> = log.lock().unwrap().iter().rev().take(8).rev().cloned().collect();
                return Err(format!("llama-server ist beendet ({status}). Letzte Ausgabe:\n{}", tail.join("\n")));
            }
            if started.elapsed() > LOAD_TIMEOUT {
                let _ = child.kill().await;
                return Err("llama-server hat das Modell nicht innerhalb von 10 Minuten geladen".into());
            }
            match self.http.get(&health).send().await {
                Ok(r) if r.status().is_success() => break,
                _ => tokio::time::sleep(Duration::from_millis(250)).await,
            }
        }
        *guard = Some(Running { path: path.to_path_buf(), ctx, gpu, embedding, port, child });
        Ok(port)
    }
}

/// `LLMCRAFT_LLAMA_SERVER`, dann `<home>/bin`, dann `PATH`.
fn find_binary() -> (Option<PathBuf>, String) {
    let exe = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
    if let Some(p) = std::env::var_os("LLMCRAFT_LLAMA_SERVER") {
        let p = PathBuf::from(p);
        return if p.is_file() {
            (Some(p), "aus LLMCRAFT_LLAMA_SERVER".into())
        } else {
            (None, format!("LLMCRAFT_LLAMA_SERVER zeigt auf {}, dort liegt keine Datei", p.display()))
        };
    }
    let own = paths::home().join("bin").join(exe);
    if own.is_file() {
        return (Some(own), "aus dem LLM-Craft-Verzeichnis".into());
    }
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            let c = dir.join(exe);
            if c.is_file() {
                return (Some(c), "aus PATH".into());
            }
        }
    }
    (
        None,
        format!(
            "weder LLMCRAFT_LLAMA_SERVER gesetzt noch {} oder PATH enthält {exe}",
            paths::home().join("bin").display()
        ),
    )
}

fn free_port() -> std::io::Result<u16> {
    let l = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(l.local_addr()?.port())
}

#[async_trait]
impl Backend for LlamaCpp {
    fn id(&self) -> &'static str {
        "llamacpp"
    }

    async fn health(&self) -> BackendHealth {
        let Some(bin) = self.binary.clone() else {
            return BackendHealth {
                backend: "llamacpp",
                reachable: false,
                version: None,
                message: Some(self.binary_note.clone()),
                hint: Some(format!(
                    "llama-server von github.com/ggml-org/llama.cpp/releases nach {} legen oder LLMCRAFT_LLAMA_SERVER setzen",
                    paths::home().join("bin").display()
                )),
            };
        };
        let out = Command::new(&bin).arg("--version").stdin(Stdio::null()).output().await;
        match out {
            Ok(o) => {
                let text = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
                let version = text.lines().find(|l| l.starts_with("version:")).map(|l| l["version:".len()..].trim().to_string());
                BackendHealth {
                    backend: "llamacpp",
                    reachable: true,
                    version,
                    message: Some(format!("{} ({})", bin.display(), self.binary_note)),
                    hint: None,
                }
            }
            Err(e) => BackendHealth {
                backend: "llamacpp",
                reachable: false,
                version: None,
                message: Some(format!("{} lässt sich nicht starten: {e}", bin.display())),
                hint: None,
            },
        }
    }

    async fn models(&self) -> Result<Vec<ModelEntry>, String> {
        // Ohne llama-server keine Liste: dieselben Dateien zeigt schon die eigene Engine.
        if self.binary.is_none() {
            return Ok(Vec::new());
        }
        let mut list = tokio::task::spawn_blocking(|| local_models("llamacpp")).await.map_err(|e| e.to_string())?;
        if let Some(r) = self.running.lock().await.as_ref() {
            for m in list.iter_mut() {
                if m.path.as_deref() == Some(r.path.as_path()) {
                    m.state = ModelState::Loaded;
                    m.context_length = Fact::known(r.ctx as u64);
                    m.keep_alive_remaining_s = Fact::unsupported("llama-server läuft, bis ein anderes Modell kommt oder LLM Craft endet");
                }
            }
        }
        Ok(list)
    }

    async fn load(&self, model: &str, opts: &LoadOptions, pin: bool) -> Result<LoadReport, String> {
        opts.check()?;
        if pin {
            return Err(NO_PIN.into());
        }
        if opts.keep_alive.is_some() {
            return Err(NO_KEEP_ALIVE.into());
        }
        let entry = self
            .models()
            .await?
            .into_iter()
            .find(|m| m.id.eq_ignore_ascii_case(model))
            .ok_or_else(|| format!("keine lokale GGUF-Datei {model:?}"))?;
        let path = entry.path.ok_or_else(|| format!("keine lokale GGUF-Datei {model:?}"))?;
        // Embedding-Modelle gleich im Embedding-Modus vorwärmen.
        let embedding = entry.embedding.get() == Some(&true);
        let ctx = opts.context_length.unwrap_or(DEFAULT_CONTEXT);
        let was = self
            .running
            .lock()
            .await
            .as_ref()
            .is_some_and(|r| r.path == path && r.ctx == ctx && r.gpu == opts.gpu && r.embedding == embedding);
        let start = Instant::now();
        let (tx, mut rx) = mpsc::channel(64);
        self.ensure_server(&path, ctx, opts.gpu, embedding, &tx).await?;
        drop(tx);
        let mut notes = Vec::new();
        while let Some(ev) = rx.recv().await {
            if let Event::Status { note: Some(n), .. } = ev {
                notes.push(n);
            }
        }
        Ok(LoadReport {
            load_ms: if was { Fact::known_with_note(0.0, "war schon geladen") } else { Fact::known(crate::ms_since(start)) },
            context_length: Fact::known(ctx as u64),
            notes,
        })
    }

    async fn unload(&self, model: &str) -> Result<bool, String> {
        let mut guard = self.running.lock().await;
        let is_this = match guard.as_ref() {
            Some(r) => r.path.file_stem().is_some_and(|s| {
                let s = s.to_string_lossy();
                s.eq_ignore_ascii_case(model) || s.to_ascii_lowercase().starts_with(&format!("{}-00001-of-", model.to_ascii_lowercase()))
            }),
            None => false,
        };
        if !is_this {
            return Ok(false);
        }
        if let Some(mut r) = guard.take() {
            let _ = r.child.kill().await;
        }
        Ok(true)
    }

    async fn set_pinned(&self, _model: &str, _pinned: bool) -> Result<(), String> {
        Err(NO_PIN.into())
    }

    async fn chat(&self, req: ChatRequest, tx: mpsc::Sender<Event>) {
        let start = Instant::now();
        if req.load.keep_alive.is_some() {
            let _ = tx.send(Event::Error { message: NO_KEEP_ALIVE.into() }).await;
            return;
        }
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
        let ctx = req.load.context_length.unwrap_or(DEFAULT_CONTEXT);
        let port = match self.ensure_server(&path, ctx, req.load.gpu, false, &tx).await {
            Ok(p) => p,
            Err(e) => {
                let _ = tx.send(Event::Error { message: e }).await;
                return;
            }
        };
        let load_ms = crate::ms_since(start);

        let mut body = json!({"messages": openai_messages(&req.messages), "stream": true});
        // llama-server läuft mit `--jinja` und setzt Tools über die Vorlage der Datei ein.
        if !req.tools.is_empty() {
            body["tools"] = openai_tools(&req.tools);
        }
        body.as_object_mut().expect("Objekt").extend(sampling_fields(&req.sampling));
        if let Some(t) = req.think {
            body["chat_template_kwargs"] = json!({"enable_thinking": t});
        }

        let gen_start = Instant::now();
        let resp = match self.http.post(format!("http://127.0.0.1:{port}/v1/chat/completions")).json(&body).send().await {
            Ok(r) => r,
            Err(e) => {
                let _ = tx.send(Event::Error { message: format!("llama-server nicht erreichbar: {e}") }).await;
                return;
            }
        };
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            let _ = tx.send(Event::Error { message: format!("llama-server: HTTP {status}: {text}") }).await;
            return;
        }
        let _ = tx.send(Event::status(Phase::Accepted)).await;
        let _ = tx.send(Event::status(Phase::ProcessingPrompt)).await;

        let mut first = None;
        match pump_openai(resp, &tx, &mut first).await {
            Ok(tail) => {
                let mut m = base_metrics(gen_start, first, &tail, "llama-server");
                m.total_ms = Fact::known(crate::ms_since(start));
                m.load_ms = Fact::known(load_ms);
                if let Some(t) = &tail.extra {
                    if let Some(n) = t["prompt_n"].as_u64() {
                        m.prompt_tokens = Fact::known(n);
                    }
                    if let Some(n) = t["predicted_n"].as_u64() {
                        m.completion_tokens = Fact::known(n);
                    }
                    if let Some(v) = t["prompt_per_second"].as_f64() {
                        m.prompt_tokens_per_second = Fact::known(v);
                    }
                    if let Some(v) = t["predicted_per_second"].as_f64() {
                        m.tokens_per_second = Fact::known(v);
                    }
                }
                let _ = tx.send(Event::Done { metrics: m }).await;
            }
            Err(e) => {
                let _ = tx.send(Event::Error { message: e }).await;
            }
        }
    }

    async fn embed(&self, req: EmbedRequest) -> Result<Embeddings, EmbedError> {
        if req.load.keep_alive.is_some() {
            return Err(EmbedError::Unsupported(NO_KEEP_ALIVE.into()));
        }
        let start = Instant::now();
        let entry = self
            .models()
            .await?
            .into_iter()
            .find(|m| m.id.eq_ignore_ascii_case(&req.model))
            .ok_or_else(|| format!("keine lokale GGUF-Datei {:?}", req.model))?;
        let path = entry.path.ok_or_else(|| format!("keine lokale GGUF-Datei {:?}", req.model))?;
        // Nur Embedding-Modelle: Bei einem Chat-Modell hat die Datei kein
        // Pooling, und llama-server lieferte Vektoren je Token statt je Text.
        if entry.embedding.get() != Some(&true) {
            return Err(EmbedError::Unsupported(format!(
                "{} ist laut GGUF-Kopf kein Embedding-Modell (kein pooling_type, keine Encoder-Architektur)",
                req.model
            )));
        }
        let ctx = req.load.context_length.unwrap_or(DEFAULT_CONTEXT);
        // Statusmeldungen gibt es bei Embeddings nicht; der Kanal nimmt sie nur auf.
        let (tx, _rx) = mpsc::channel(16);
        let reused = self
            .running
            .lock()
            .await
            .as_ref()
            .is_some_and(|r| r.path == path && r.ctx == ctx && r.gpu == req.load.gpu && r.embedding);
        let port = self.ensure_server(&path, ctx, req.load.gpu, true, &tx).await?;
        let load_ms = crate::ms_since(start);
        let compute = Instant::now();
        let resp = self
            .http
            .post(format!("http://127.0.0.1:{port}/v1/embeddings"))
            .json(&json!({"input": req.input, "encoding_format": "float"}))
            .send()
            .await
            .map_err(|e| format!("llama-server nicht erreichbar: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(crate::http_embed_error(status, format!("llama-server: HTTP {status}: {text}")));
        }
        let v: Value = resp.json().await.map_err(|e| format!("llama-server: Antwort nicht lesbar: {e}"))?;
        let (vectors, tokens) = crate::parse_openai_embeddings(&v, "llama-server")?;
        let compute_ms = crate::ms_since(compute);
        let mut m = EmbedMetrics::unknown("llama-server meldet das nicht");
        m.total_ms = Fact::known(crate::ms_since(start));
        m.load_ms = if reused { Fact::known_with_note(0.0, "war schon geladen") } else { Fact::known(load_ms) };
        m.prompt_tokens = Fact::from_option(tokens, "llama-server nennt die Tokenzahl nicht");
        m.tokens_per_second = match tokens {
            Some(n) if compute_ms > 0.0 => Fact::known_with_note(n as f64 / (compute_ms / 1000.0), "gemessen am Client"),
            _ => Fact::unknown("nicht messbar"),
        };
        m.pooling = Fact::unsupported("llama-server nimmt das Pooling aus dem GGUF-Kopf und nennt es nicht");
        let dimensions = vectors.first().map(Vec::len).unwrap_or(0);
        Ok(Embeddings { vectors, dimensions, metrics: m, notes: Vec::new() })
    }

    async fn shutdown(&self) {
        if let Some(mut r) = self.running.lock().await.take() {
            let _ = r.child.kill().await;
        }
    }
}

/// Sampling-Felder für `/v1/chat/completions` von llama-server. Er kennt alle
/// Parameter, auch `top_k`, `min_p`, `repeat_penalty` und `repeat_last_n`.
fn sampling_fields(s: &Sampling) -> serde_json::Map<String, Value> {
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
    put("max_tokens", s.max_tokens.map(|x| json!(x)));
    put("seed", s.seed.map(|x| json!(x)));
    put("stop", (!s.stop.is_empty()).then(|| json!(s.stop)));
    m
}

#[cfg(test)]
mod sampling_tests {
    use super::sampling_fields;
    use llmc_core::Sampling;
    use serde_json::json;

    #[test]
    fn field_names() {
        let s = Sampling { top_k: Some(20), min_p: Some(0.1), repeat_penalty: Some(1.1), repeat_last_n: Some(32), max_tokens: Some(5), ..Default::default() };
        let m = sampling_fields(&s);
        assert_eq!(m["top_k"], json!(20));
        assert_eq!(m["min_p"], json!(0.1f32));
        assert_eq!(m["repeat_penalty"], json!(1.1f32));
        assert_eq!(m["repeat_last_n"], json!(32));
        assert_eq!(m["max_tokens"], json!(5));
        assert!(!m.contains_key("temperature"), "nicht gesetzt heißt: nicht senden");
        assert!(sampling_fields(&Sampling::default()).is_empty());
    }
}
