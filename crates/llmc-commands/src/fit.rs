//! `model.info` and `model.fit`: find a model (a GGUF file, a local model or a
//! Hugging Face repo), read its GGUF header and estimate the memory it needs.

use crate::{CmdError, Ctx, Effect, command, schema};
use llmc_core::{Fact, human_bytes};
use llmc_gguf::{GgufHeader, KvType, ModelSummary};
use llmc_hub::Variant;
use llmc_hw::{FitInput, FitReport};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// What a target resolved to.
pub enum Resolved {
    Local { path: PathBuf, header: Box<GgufHeader>, weights: u64 },
    Remote { variant: Variant, header: Box<GgufHeader> },
}

impl Resolved {
    pub fn header(&self) -> &GgufHeader {
        match self {
            Resolved::Local { header, .. } | Resolved::Remote { header, .. } => header,
        }
    }

    /// Size of the weights on disk, all parts together.
    pub fn weights(&self) -> u64 {
        match self {
            Resolved::Local { weights, .. } => *weights,
            Resolved::Remote { variant, .. } => variant.total_size(),
        }
    }

    pub fn source(&self) -> String {
        match self {
            Resolved::Local { path, .. } => path.display().to_string(),
            Resolved::Remote { variant, .. } => format!("{}/{} (Hugging Face)", variant.repo, variant.display_name()),
        }
    }
}

/// Free memory at one moment, for the estimate.
#[derive(Debug, Clone, Serialize)]
pub struct HwSnapshot {
    /// The inference GPU's name, if one was found.
    pub gpu: Option<String>,
    pub vram_total: Fact<u64>,
    pub vram_free: Fact<u64>,
    pub ram_available: Fact<u64>,
}

impl HwSnapshot {
    pub fn from_parts(gpus: &llmc_hw::GpuReport, memory: &llmc_hw::Memory) -> Self {
        match gpus.primary() {
            Some(g) => HwSnapshot {
                gpu: Some(g.name.clone()),
                vram_total: g.vram_total_bytes.clone(),
                vram_free: g.vram_free_bytes(),
                ram_available: memory.available_bytes.clone(),
            },
            None => {
                let note = format!("no GPU found: {}", gpus.note.clone().unwrap_or_default());
                HwSnapshot {
                    gpu: None,
                    vram_total: Fact::unknown(note.clone()),
                    vram_free: Fact::unknown(note),
                    ram_available: memory.available_bytes.clone(),
                }
            }
        }
    }

    /// Reads GPU and memory now. Blocking.
    pub fn read() -> Self {
        Self::from_parts(&llmc_hw::gpus(), &llmc_hw::memory())
    }
}

pub(crate) async fn hw_snapshot() -> Result<HwSnapshot, CmdError> {
    tokio::task::spawn_blocking(HwSnapshot::read).await.map_err(|e| CmdError::failed(format!("hardware could not be read: {e}")))
}

/// Where a model computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Compute {
    /// On the graphics card; what does not fit runs on the CPU.
    Gpu,
    /// On the CPU, in main memory.
    Cpu,
}

/// Whether a downloaded GGUF file can run on the graphics card on this
/// machine: there is a GPU and a backend that uses it (llama-server). The
/// built-in engine computes on the CPU.
pub(crate) async fn local_compute(ctx: &Ctx, hw: &HwSnapshot) -> Compute {
    if hw.gpu.is_none() {
        return Compute::Cpu;
    }
    match ctx.engine.backends().find(|b| b.id() == "llamacpp") {
        Some(b) if b.health().await.reachable => Compute::Gpu,
        _ => Compute::Cpu,
    }
}

/// The memory estimate for where the model computes: against free graphics
/// memory on the GPU, against free main memory on the CPU.
pub fn estimate_on(compute: Compute, summary: &ModelSummary, weights: u64, context_length: u32, kv: KvType, hw: &HwSnapshot) -> FitReport {
    match compute {
        Compute::Gpu => estimate(summary, weights, context_length, kv, hw),
        Compute::Cpu => llmc_hw::estimate_cpu(&FitInput {
            weights_bytes: weights,
            kv_bytes_per_token: summary.kv_bytes_per_token(kv),
            context_length: context_length as u64,
            vram_free_bytes: hw.vram_free.clone(),
            ram_available_bytes: hw.ram_available.clone(),
        }),
    }
}

/// The memory estimate for a model on the graphics card at a context length.
pub fn estimate(summary: &ModelSummary, weights: u64, context_length: u32, kv: KvType, hw: &HwSnapshot) -> FitReport {
    llmc_hw::estimate(&FitInput {
        weights_bytes: weights,
        kv_bytes_per_token: summary.kv_bytes_per_token(kv),
        context_length: context_length as u64,
        vram_free_bytes: hw.vram_free.clone(),
        ram_available_bytes: hw.ram_available.clone(),
    })
}

pub(crate) fn parse_kv(kv: Option<&str>) -> Result<KvType, CmdError> {
    match kv {
        None => Ok(KvType::default()),
        Some(s) => KvType::parse(s).ok_or_else(|| CmdError::invalid("kv must be one of f16, q8_0, q4_0")),
    }
}

pub(crate) fn check_context(c: u32) -> Result<(), CmdError> {
    if (256..=1_048_576).contains(&c) { Ok(()) } else { Err(CmdError::invalid("context_length must be between 256 and 1048576")) }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetArgs {
    /// A GGUF file, a local model (`llmcraft/name`) or a Hugging Face repo (`owner/name`).
    pub target: String,
    /// For a repo: the quantization (default Q4_K_M).
    #[serde(default)]
    pub quant: Option<String>,
    /// For a repo: the exact file.
    #[serde(default)]
    pub file: Option<String>,
}

/// Finds the model a target names and reads its GGUF header.
pub async fn resolve(ctx: &Ctx, t: &TargetArgs) -> Result<Resolved, CmdError> {
    if t.target.trim().is_empty() {
        return Err(CmdError::invalid("target is empty"));
    }
    if t.quant.is_some() && t.file.is_some() {
        return Err(CmdError::invalid("quant and file exclude each other"));
    }
    let path = PathBuf::from(&t.target);
    if path.is_file() {
        return local(ctx, path).await;
    }
    let is_backend_name = ctx.engine.backends().any(|b| t.target.strip_prefix(b.id()).is_some_and(|rest| rest.starts_with('/')));
    if !is_backend_name && llmc_hub::validate_repo(&t.target).is_ok() {
        let variants = ctx.hub.variants(&t.target).await.map_err(|e| CmdError::failed(e.to_string()))?;
        let variant = llmc_hub::pick_variant(&variants, t.quant.as_deref(), t.file.as_deref()).map_err(CmdError::not_found)?;
        let Some(first) = variant.files.first() else {
            return Err(CmdError::not_found(format!("{} has no files", t.target)));
        };
        let header = ctx
            .hub
            .remote_header(&variant.repo, &first.path)
            .await
            .map_err(|e| CmdError::failed(format!("the header of {} cannot be read: {e}", variant.display_name())))?;
        return Ok(Resolved::Remote { variant, header: Box::new(header) });
    }
    let entry = ctx.engine.resolve(&t.target).await.map_err(CmdError::not_found)?;
    match entry.path {
        Some(p) => local(ctx, p).await,
        None => Err(CmdError::new(
            crate::ErrorKind::Unsupported,
            format!(
                "{} is managed by {}, whose file LLM Craft cannot read. A GGUF file or a Hugging Face repo works.",
                entry.full_name(),
                entry.backend
            ),
        )),
    }
}

async fn local(ctx: &Ctx, path: PathBuf) -> Result<Resolved, CmdError> {
    let path = ctx.readable(&path)?;
    tokio::task::spawn_blocking(move || {
        let header = llmc_gguf::read_header_from_file(&path)
            .map_err(|e| CmdError::failed(format!("{} cannot be read: {e}", path.display())))?
            .map_err(|e| CmdError::failed(format!("{} is not a readable GGUF file: {e}", path.display())))?;
        let weights = llmc_engine::gguf_total_size(&path);
        Ok(Resolved::Local { path, header: Box::new(header), weights })
    })
    .await
    .map_err(|e| CmdError::failed(e.to_string()))?
}

#[derive(Debug, Clone, Serialize)]
pub struct InfoReport {
    pub source: String,
    pub weights_bytes: u64,
    pub summary: ModelSummary,
    pub metadata: BTreeMap<String, llmc_gguf::Value>,
}

pub async fn info(ctx: &Ctx, args: TargetArgs) -> Result<InfoReport, CmdError> {
    let r = resolve(ctx, &args).await?;
    Ok(InfoReport { source: r.source(), weights_bytes: r.weights(), summary: r.header().summary(), metadata: r.header().metadata.clone() })
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitArgs {
    pub target: String,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub file: Option<String>,
    /// Context length in tokens (default 8192).
    #[serde(default)]
    pub context_length: Option<u32>,
    /// Data type of the KV cache: f16, q8_0 or q4_0.
    #[serde(default)]
    pub kv: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FitResult {
    pub source: String,
    pub context_length: u32,
    pub kv_type: KvType,
    /// Where the model would compute on this machine; the estimate is for that.
    pub compute: Compute,
    pub hardware: HwSnapshot,
    pub report: FitReport,
}

pub async fn fit(ctx: &Ctx, args: FitArgs) -> Result<FitResult, CmdError> {
    let context_length = args.context_length.unwrap_or(llmc_engine::DEFAULT_CONTEXT);
    check_context(context_length)?;
    let kv = parse_kv(args.kv.as_deref())?;
    let r = resolve(ctx, &TargetArgs { target: args.target, quant: args.quant, file: args.file }).await?;
    let hardware = hw_snapshot().await?;
    let compute = local_compute(ctx, &hardware).await;
    let report = estimate_on(compute, &r.header().summary(), r.weights(), context_length, kv, &hardware);
    Ok(FitResult { source: r.source(), context_length, kv_type: kv, compute, hardware, report })
}

/// One line naming the GPU and its free memory, for people.
pub fn gpu_line(hw: &HwSnapshot) -> Option<(String, String, String)> {
    hw.gpu.clone().map(|name| (name, hw.vram_free.explain(|b| human_bytes(*b)), hw.vram_total.show(|b| human_bytes(*b))))
}

fn target_props() -> serde_json::Value {
    json!({
        "target": schema::string("A GGUF file, a local model (llmcraft/name) or a Hugging Face repo (owner/name)"),
        "quant": schema::string("For a repo: the quantization, e.g. Q4_K_M (the default)"),
        "file": schema::string("For a repo: the exact file"),
    })
}

command!(
    InfoCmd,
    "model.info",
    "Model metadata",
    "Reads the metadata of a GGUF file: architecture, size, quantization, context length, chat template, licence. For a Hugging Face repo only the header is fetched, not the file.",
    Effect::Network,
    schema::object(target_props(), &["target"]),
    info
);

command!(
    FitCmd,
    "model.fit",
    "Does the model fit?",
    "Estimates whether a model fits into memory at a context length: fits, tight, partly on the CPU, too large, or not estimable with the reason. The estimate is against graphics memory when a GPU backend (llama-server) is available, otherwise against main memory, because the built-in engine computes on the CPU; `compute` says which.",
    Effect::Network,
    schema::object(
        {
            let mut p = target_props();
            p["context_length"] = schema::integer("Context length in tokens (default 8192)", 256, 1_048_576);
            p["kv"] = schema::one_of("Data type of the KV cache (default f16)", &["f16", "q8_0", "q4_0"]);
            p
        },
        &["target"]
    ),
    fit
);
