//! Wo LLM Craft seine Daten ablegt.
//!
//! Die Orte folgen der Speicherregel der Craft-Suite: Modelle liegen im
//! gemeinsamen Modellordner der Suite (`ArtCraft/models`), damit jede Craft-App
//! sie findet und kein Aufräumen sie löscht. Chats liegen im Datenordner der
//! App, Einstellungen in `config.toml` (siehe `llmc-commands`).
//!
//! `LLMCRAFT_HOME` legt alles in einen Ordner: Tests und Agenten berühren dann
//! weder den Modellordner der Suite noch die Einstellungen des Nutzers.

use std::path::PathBuf;
use std::sync::RwLock;

/// Modellordner aus den Einstellungen; gesetzt, sobald sie gelesen sind.
static MODELS_OVERRIDE: RwLock<Option<PathBuf>> = RwLock::new(None);

fn env_dir(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// `LLMCRAFT_HOME`, falls gesetzt.
pub fn isolated_home() -> Option<PathBuf> {
    env_dir("LLMCRAFT_HOME")
}

/// Datenordner der App: `LLMCRAFT_HOME`, sonst das lokale Datenverzeichnis des
/// Systems (`%LOCALAPPDATA%\llmcraft`, `~/.local/share/llmcraft`, …).
pub fn home() -> PathBuf {
    isolated_home().unwrap_or_else(|| local_data().join("llmcraft"))
}

fn local_data() -> PathBuf {
    dirs::data_local_dir().or_else(dirs::home_dir).unwrap_or_else(|| PathBuf::from("."))
}

/// Der gemeinsame Modellordner der Craft-Suite (`%LOCALAPPDATA%\ArtCraft\models`,
/// `$XDG_DATA_HOME/ArtCraft/models`).
pub fn suite_models_dir() -> PathBuf {
    local_data().join("ArtCraft").join("models")
}

/// Der Ordner, den LLM Craft vor dem Umzug in den Suite-Ordner nutzte.
pub fn legacy_models_dir() -> PathBuf {
    home().join("models")
}

/// Legt den Modellordner aus den Einstellungen fest (`None`: Vorgabe).
pub fn set_models_dir(dir: Option<PathBuf>) {
    *MODELS_OVERRIDE.write().unwrap_or_else(std::sync::PoisonError::into_inner) = dir;
}

/// Wohin Modelle geladen werden. Der Reihe nach: `LLMCRAFT_MODELS`, der Ordner
/// aus den Einstellungen, mit `LLMCRAFT_HOME` dessen `models`, sonst der
/// Modellordner der Suite.
pub fn models_dir() -> PathBuf {
    if let Some(p) = env_dir("LLMCRAFT_MODELS") {
        return p;
    }
    if let Some(p) = MODELS_OVERRIDE.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone() {
        return p;
    }
    if isolated_home().is_some() {
        return legacy_models_dir();
    }
    suite_models_dir()
}

/// Gespeicherte Chats.
pub fn chats_dir() -> PathBuf {
    home().join("chats")
}

/// Weitere Modellordner, die ohne Kopieren mitgenutzt werden (nur GGUF-Dateien):
/// der frühere Ordner von LLM Craft und die Ordner von LM Studio.
pub fn foreign_model_dirs() -> Vec<(&'static str, PathBuf)> {
    let mut out = Vec::new();
    let legacy = legacy_models_dir();
    if legacy.is_dir() && legacy != models_dir() {
        out.push(("llmcraft", legacy));
    }
    if isolated_home().is_some() {
        return out;
    }
    if let Some(h) = dirs::home_dir() {
        let lms = h.join(".lmstudio").join("models");
        if lms.is_dir() {
            out.push(("lmstudio", lms));
        }
        let old = h.join(".cache").join("lm-studio").join("models");
        if old.is_dir() {
            out.push(("lmstudio", old));
        }
    }
    out
}
