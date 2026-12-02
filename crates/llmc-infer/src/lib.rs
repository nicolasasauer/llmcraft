//! Die eigene Inferenz-Engine von LLM Craft.
//!
//! Lädt GGUF-Modelle direkt (speicherabgebildet), tokenisiert, rechnet den
//! Transformer auf der CPU (parallel, mit AVX2 wo vorhanden) und sampelt die
//! Antwort. Keine fremden Programme, kein C++, kein Server-Prozess: alles in
//! reinem Rust im selben Prozess wie die App.

mod f16;
pub mod gguf;
pub mod model;
pub mod ops;
pub mod quant;
pub mod sampler;
pub mod session;
pub mod template;
pub mod tokenizer;
mod unicode_tables;

pub use model::{Config, KvCache, Model, SUPPORTED_ARCHS};
pub use sampler::{Sampler, SamplerConfig};
pub use session::{GenEvent, GenerateParams, Session, Stats, StopReason};
pub use template::{ChatTemplate, Family, Msg, Role};
pub use tokenizer::{Segment, Tokenizer};

pub use quant::{kernel, Kernel};

/// Rechen-Threads der Engine.
///
/// Vorgabe sind die physischen Kerne, auf Apple Silicon nur die
/// Leistungskerne: Hyperthreads und Effizienzkerne bremsen diese Art Rechnung
/// eher, als dass sie helfen. `LLMCRAFT_THREADS` setzt die Zahl von Hand.
pub fn threads() -> usize {
    pool().map_or_else(rayon::current_num_threads, rayon::ThreadPool::current_num_threads)
}

/// Der eigene Thread-Pool der Engine (getrennt vom globalen, damit die
/// Einstellung nicht mit anderem Code im selben Prozess kollidiert).
/// `None`, wenn das System keinen eigenen Pool hergibt; dann rechnet
/// [`in_pool`] im globalen Pool von rayon weiter.
pub(crate) fn pool() -> Option<&'static rayon::ThreadPool> {
    use std::sync::OnceLock;
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new().num_threads(default_threads()).thread_name(|i| format!("llmc-infer-{i}")).build().ok()
    })
    .as_ref()
}

/// Führt `f` im Pool der Engine aus.
pub(crate) fn in_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    match pool() {
        Some(p) => p.install(f),
        None => f(),
    }
}

fn default_threads() -> usize {
    let available = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    if let Some(n) = std::env::var("LLMCRAFT_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        if n >= 1 {
            return n.min(256);
        }
    }
    // `available` berücksichtigt Begrenzungen (Container, Affinität), die Zahl
    // der physischen Kerne nicht: das Kleinere von beiden gilt.
    performance_cores().unwrap_or_else(num_cpus::get_physical).clamp(1, available)
}

/// Apple Silicon: Zahl der Leistungskerne. Sonst `None`.
fn performance_cores() -> Option<usize> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "hw.perflevel0.physicalcpu"]).output().ok()?;
        String::from_utf8_lossy(&out.stdout).trim().parse::<usize>().ok().filter(|&n| n >= 1)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Kann die Engine ein Modell mit diesem GGUF-Kopf rechnen? `Err` nennt den Grund.
/// Prüft Architektur, Tokenizer und Tensortypen, ohne die Datei zu laden.
pub fn check_support(h: &llmc_gguf::GgufHeader) -> Result<(), String> {
    let arch = h.metadata.get("general.architecture").and_then(llmc_gguf::Value::as_str).unwrap_or("");
    if !SUPPORTED_ARCHS.contains(&arch) {
        return Err(format!("Architektur {arch:?} kann die eigene Engine noch nicht rechnen"));
    }
    match h.metadata.get("tokenizer.ggml.model").and_then(llmc_gguf::Value::as_str) {
        Some("gpt2") | Some("llama") => {}
        Some(other) => return Err(format!("Tokenizer {other:?} wird noch nicht unterstützt")),
        None => return Err("kein Tokenizer in der Datei".into()),
    }
    if h.tensors.iter().any(|t| t.name.contains("_exps")) {
        return Err("Mixture-of-Experts-Modelle werden noch nicht unterstützt".into());
    }
    if let Some(t) = h.tensors.iter().find(|t| quant::GgmlType::from_id(t.ggml_type).is_err()) {
        return Err(format!("Tensortyp {} wird noch nicht unterstützt", quant::type_name(t.ggml_type)));
    }
    Ok(())
}
