//! `app.doctor`: checks backends, GPU, memory, the model folders and Hugging Face.
//! A missing backend is no reason to stop; the report names what is missing.

use crate::secrets::{TokenStatus, hf_token_status};
use crate::{CmdError, Ctx, Effect, command, schema};
use llmc_core::paths;
use llmc_engine::BackendHealth;
use llmc_hw::{GpuReport, Memory};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DoctorArgs {}

#[derive(Debug, Clone, Serialize)]
pub struct DoctorReport {
    pub backends: Vec<BackendHealth>,
    pub gpus: GpuReport,
    pub memory: Memory,
    /// Where models are downloaded to.
    pub models_dir: String,
    pub local_models: usize,
    /// Other model folders that are used without copying.
    pub shared_dirs: Vec<String>,
    /// The settings file; `null` when settings are kept in memory.
    pub settings_file: Option<String>,
    pub chats_dir: String,
    pub huggingface_reachable: bool,
    /// Why Hugging Face cannot be reached, if it cannot.
    pub huggingface_error: Option<String>,
    pub hf_token: TokenStatus,
}

impl DoctorReport {
    /// At least one backend can be reached.
    pub fn any_backend(&self) -> bool {
        self.backends.iter().any(|b| b.reachable)
    }
}

pub async fn doctor(ctx: &Ctx, _args: DoctorArgs) -> Result<DoctorReport, CmdError> {
    let (backends, hf, local, gpus, token) = tokio::join!(
        ctx.engine.health(),
        hf_reachable(),
        tokio::task::spawn_blocking(llmc_engine::local_models),
        tokio::task::spawn_blocking(llmc_hw::gpus),
        tokio::task::spawn_blocking(hf_token_status),
    );
    let gpus = gpus.map_err(|e| CmdError::failed(format!("GPU detection: {e}")))?;
    let hf_token = token.map_err(|e| CmdError::failed(format!("keychain: {e}")))?;
    Ok(DoctorReport {
        backends,
        gpus,
        memory: llmc_hw::memory(),
        models_dir: paths::models_dir().display().to_string(),
        local_models: local.map(|l| l.len()).unwrap_or(0),
        shared_dirs: paths::foreign_model_dirs().iter().map(|(_, p)| p.display().to_string()).collect(),
        settings_file: ctx.settings.path().map(|p| p.display().to_string()),
        chats_dir: ctx.chats.dir().display().to_string(),
        huggingface_reachable: hf.is_ok(),
        huggingface_error: hf.err(),
        hf_token,
    })
}

async fn hf_reachable() -> Result<(), String> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .user_agent(concat!("llmcraft/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| e.to_string())?;
    match client.get("https://huggingface.co/api/models?limit=1").send().await {
        Ok(r) if r.status().is_success() => Ok(()),
        Ok(r) => Err(format!("HTTP {}", r.status())),
        Err(e) => Err(e.to_string()),
    }
}

command!(
    Cmd,
    "app.doctor",
    "Diagnosis",
    "Checks the backends (the built-in engine; optionally llama.cpp, Ollama, LM Studio), GPU, memory, the model folders, the settings file and Hugging Face, and names what is missing.",
    Effect::Network,
    schema::object(json!({}), &[]),
    doctor
);
