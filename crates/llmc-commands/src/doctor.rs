//! `app.doctor`: prüft Backends, GPU, Speicher, Modellordner, Hugging Face und
//! die Web-Recherche.
//! Ein fehlendes Backend ist kein Abbruchgrund; der Bericht nennt, was fehlt.

use crate::{command, schema, CmdError, Ctx, Effect};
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
    pub models_dir: String,
    pub local_models: usize,
    pub shared_dirs: Vec<String>,
    pub huggingface_reachable: bool,
    /// Grund, wenn Hugging Face nicht erreichbar ist.
    pub huggingface_error: Option<String>,
    pub hf_token_set: bool,
    /// Web-Recherche: SearXNG gesetzt und erreichbar, Seitenabruf freigegeben.
    pub research: llmc_web::ResearchHealth,
}

impl DoctorReport {
    /// Mindestens ein Backend ist erreichbar.
    pub fn any_backend(&self) -> bool {
        self.backends.iter().any(|b| b.reachable)
    }
}

pub async fn doctor(ctx: &Ctx, _args: DoctorArgs) -> Result<DoctorReport, CmdError> {
    let web = llmc_web::Config::from_env();
    let (backends, hf, local, gpus, research) = tokio::join!(
        ctx.engine.health(),
        hf_reachable(),
        tokio::task::spawn_blocking(llmc_engine::local_models),
        tokio::task::spawn_blocking(llmc_hw::gpus),
        llmc_web::health(&web),
    );
    let gpus = gpus.map_err(|e| CmdError::failed(format!("GPU-Erkennung: {e}")))?;
    Ok(DoctorReport {
        backends,
        gpus,
        memory: llmc_hw::memory(),
        models_dir: paths::models_dir().display().to_string(),
        local_models: local.map(|l| l.len()).unwrap_or(0),
        shared_dirs: paths::foreign_model_dirs().iter().map(|(_, p)| p.display().to_string()).collect(),
        huggingface_reachable: hf.is_ok(),
        huggingface_error: hf.err(),
        hf_token_set: std::env::var("HF_TOKEN").is_ok_and(|t| !t.trim().is_empty()),
        research,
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
    "Diagnose",
    "Prüft Backends (eigene Engine; optional llama.cpp, Ollama, LM Studio), GPU, Arbeitsspeicher, Modellordner, Hugging Face und die Web-Recherche (SearXNG, Seitenabruf) und nennt, was fehlt.",
    Effect::Network,
    schema::object(json!({}), &[]),
    doctor
);
