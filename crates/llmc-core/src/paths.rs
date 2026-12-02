//! Wo LLM Craft seine Daten ablegt.

use std::path::PathBuf;

/// Wurzelverzeichnis: `LLMCRAFT_HOME`, sonst das lokale Datenverzeichnis des
/// Systems (`%LOCALAPPDATA%\llmcraft`, `~/.local/share/llmcraft`, …).
pub fn home() -> PathBuf {
    if let Some(p) = std::env::var_os("LLMCRAFT_HOME") {
        return PathBuf::from(p);
    }
    dirs::data_local_dir()
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("llmcraft")
}

/// Eigene Modelle: `<home>/models`, überschreibbar mit `LLMCRAFT_MODELS`.
pub fn models_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("LLMCRAFT_MODELS") {
        return PathBuf::from(p);
    }
    home().join("models")
}

/// Fremde Modellordner, die ohne Kopieren mitgenutzt werden (nur GGUF-Dateien).
pub fn foreign_model_dirs() -> Vec<(&'static str, PathBuf)> {
    let mut out = Vec::new();
    if let Some(h) = dirs::home_dir() {
        let lms = h.join(".lmstudio").join("models");
        if lms.is_dir() {
            out.push(("lmstudio", lms));
        }
        let legacy = h.join(".cache").join("lm-studio").join("models");
        if legacy.is_dir() {
            out.push(("lmstudio", legacy));
        }
    }
    out
}
