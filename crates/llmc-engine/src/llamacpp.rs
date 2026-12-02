//! Eigene GGUF-Dateien, ausgeführt mit `llama-server` als Unterprozess.
//!
//! Gekapselt hinter dem `Backend`-Trait: Später kann hier eingebundenes
//! llama.cpp (oder candle) stehen, ohne dass sich etwas anderes ändert.
//! Der Server bleibt für Folgefragen mit denselben Ladeoptionen am Leben und
//! wird beim Beenden gestoppt.

use crate::sse::{base_metrics, pump_openai};
use crate::{http, Backend, BackendHealth, ModelEntry, ModelState};
use async_trait::async_trait;
use llmc_core::{paths, ChatRequest, Event, Fact, GpuMode, Phase, Role};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, Mutex};

/// Vorgabe, wenn keine Kontextlänge angegeben ist. llama-server nähme sonst
/// die Trainingslänge des Modells, oft 128k und mehr, und liefe in den Speicherrand.
pub const DEFAULT_CONTEXT: u32 = 8192;
const LOAD_TIMEOUT: Duration = Duration::from_secs(600);

struct Running {
    path: PathBuf,
    ctx: u32,
    gpu: GpuMode,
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

    async fn ensure_server(&self, path: &Path, ctx: u32, gpu: GpuMode, tx: &mpsc::Sender<Event>) -> Result<u16, String> {
        let mut guard = self.running.lock().await;
        if let Some(r) = guard.as_mut() {
            let alive = matches!(r.child.try_wait(), Ok(None));
            if alive && r.path == path && r.ctx == ctx && r.gpu == gpu {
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
        *guard = Some(Running { path: path.to_path_buf(), ctx, gpu, port, child });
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

/// Ist das der erste Teil (oder eine ungeteilte Datei)? Projektoren zählen nicht.
fn is_primary_gguf(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if !lower.ends_with(".gguf") || lower.contains("mmproj") || lower.contains("imatrix") || lower.starts_with("mtp-") {
        return false;
    }
    match lower.strip_suffix(".gguf").and_then(|s| s.rsplit_once("-of-")) {
        Some((rest, _)) => rest.ends_with("-00001"),
        None => true,
    }
}

fn scan(dir: &Path, depth: u32, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() && depth < 5 {
            scan(&p, depth + 1, out);
        } else if is_primary_gguf(&e.file_name().to_string_lossy()) {
            out.push(p);
        }
    }
}

/// Größe aller Teile einer geteilten Datei zusammen.
pub fn gguf_total_size(path: &Path) -> u64 {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let single = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let Some((rest, total)) = name.strip_suffix(".gguf").and_then(|s| s.rsplit_once("-of-")) else {
        return single;
    };
    let Some(base) = rest.strip_suffix("-00001") else { return single };
    let Ok(n) = total.parse::<u32>() else { return single };
    (1..=n)
        .map(|i| {
            let p = path.with_file_name(format!("{base}-{i:05}-of-{total}.gguf"));
            std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
        })
        .sum()
}

/// Alle lokalen Modelle (eigener Ordner zuerst, dann mitgenutzte Ordner).
pub fn local_models() -> Vec<ModelEntry> {
    let mut files = Vec::new();
    scan(&paths::models_dir(), 0, &mut files);
    for (_, dir) in paths::foreign_model_dirs() {
        scan(&dir, 0, &mut files);
    }
    let mut seen = std::collections::HashSet::new();
    files
        .into_iter()
        .filter_map(|path| {
            let stem = path.file_stem()?.to_string_lossy().into_owned();
            let id = match stem.rsplit_once("-00001-of-") {
                Some((base, _)) => base.to_string(),
                None => stem,
            };
            if !seen.insert(id.to_ascii_lowercase()) {
                return None;
            }
            Some(entry_from_file(id, path))
        })
        .collect()
}

fn entry_from_file(id: String, path: PathBuf) -> ModelEntry {
    let size = gguf_total_size(&path);
    let header = llmc_gguf::read_header_from_file(&path).ok().and_then(Result::ok);
    let (arch, params, quant, ctx) = match header.as_ref().map(|h| h.summary()) {
        Some(s) => (
            s.architecture,
            match (s.size_label.get(), s.parameters.get()) {
                (Some(l), _) => Fact::known(l.clone()),
                (None, Some(p)) => Fact::known(format!("{:.1}B", *p as f64 / 1e9)),
                _ => Fact::unknown("Parameterzahl nicht ermittelbar"),
            },
            // Neue Quantisierungstypen kennt die Tabelle evtl. noch nicht:
            // dann aus dem Dateinamen, als solcher gekennzeichnet.
            match (s.quantization.is_known(), llmc_gguf::quant_from_filename(&id)) {
                (false, Some(q)) => Fact::known_with_note(q, "aus dem Dateinamen"),
                _ => s.quantization,
            },
            s.context_length,
        ),
        None => {
            let n = "GGUF-Kopf nicht lesbar";
            (Fact::unknown(n), Fact::unknown(n), Fact::from_option(llmc_gguf::quant_from_filename(&id), n), Fact::unknown(n))
        }
    };
    ModelEntry {
        backend: "llamacpp",
        id,
        state: ModelState::NotLoaded,
        architecture: arch,
        parameter_size: params,
        quantization: quant,
        disk_bytes: Fact::known(size),
        vram_bytes: Fact::unknown("nicht geladen"),
        context_length: ctx,
        thinking: Fact::unsupported("aus dem GGUF-Kopf nicht sicher ablesbar"),
        tools: Fact::unsupported("aus dem GGUF-Kopf nicht sicher ablesbar"),
        path: Some(path),
    }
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
        let mut list = tokio::task::spawn_blocking(local_models).await.map_err(|e| e.to_string())?;
        if let Some(r) = self.running.lock().await.as_ref() {
            for m in list.iter_mut() {
                if m.path.as_deref() == Some(r.path.as_path()) {
                    m.state = ModelState::Loaded;
                    m.context_length = Fact::known(r.ctx as u64);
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
        let ctx = req.load.context_length.unwrap_or(DEFAULT_CONTEXT);
        let port = match self.ensure_server(&path, ctx, req.load.gpu, &tx).await {
            Ok(p) => p,
            Err(e) => {
                let _ = tx.send(Event::Error { message: e }).await;
                return;
            }
        };
        let load_ms = crate::ms_since(start);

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
        let mut body = json!({"messages": messages, "stream": true});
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

    async fn shutdown(&self) {
        if let Some(mut r) = self.running.lock().await.take() {
            let _ = r.child.kill().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::is_primary_gguf;

    #[test]
    fn picks_first_part_and_skips_projectors() {
        assert!(is_primary_gguf("model-Q4_K_M.gguf"));
        assert!(is_primary_gguf("model-Q8_0-00001-of-00003.gguf"));
        assert!(!is_primary_gguf("model-Q8_0-00002-of-00003.gguf"));
        assert!(!is_primary_gguf("mmproj-model-f16.gguf"));
        assert!(!is_primary_gguf("readme.md"));
    }
}
