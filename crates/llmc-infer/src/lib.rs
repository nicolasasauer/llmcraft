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

/// Rechen-Threads der Engine (Vorgabe: alle logischen Kerne).
pub fn threads() -> usize {
    rayon::current_num_threads()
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
