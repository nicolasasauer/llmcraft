//! Hugging Face as a source of models: `hub.search`, `hub.files`, `hub.pull`.

use crate::fit::{Compute, HwSnapshot, check_context, estimate_on, hw_snapshot, local_compute, parse_kv};
use crate::{CmdError, Ctx, Effect, ErrorKind, Progress, command, schema};
use llmc_core::Fact;
use llmc_gguf::{KvType, ModelSummary};
use llmc_hub::{RepoHit, Variant};
use llmc_hw::{FitReport, Verdict};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::PathBuf;

fn default_limit() -> u32 {
    15
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchArgs {
    pub query: String,
    #[serde(default = "default_limit")]
    pub limit: u32,
}

pub async fn search(ctx: &Ctx, args: SearchArgs) -> Result<Vec<RepoHit>, CmdError> {
    if args.query.trim().is_empty() {
        return Err(CmdError::invalid("query is empty"));
    }
    if !(1..=100).contains(&args.limit) {
        return Err(CmdError::invalid("limit must be between 1 and 100"));
    }
    ctx.hub.search(&args.query, args.limit).await.map_err(|e| CmdError::failed(e.to_string()))
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilesArgs {
    /// The repo, e.g. `bartowski/Qwen2.5-7B-Instruct-GGUF`.
    pub repo: String,
    /// Context length the hardware check assumes (default 8192).
    #[serde(default)]
    pub context_length: Option<u32>,
    #[serde(default)]
    pub kv: Option<String>,
}

/// One quantization of a repo: its files and whether it fits.
#[derive(Debug, Clone, Serialize)]
pub struct FileRow {
    pub quant: Option<String>,
    pub files: Vec<String>,
    pub size_bytes: u64,
    /// Set for files that are not a model by themselves (a projector, an importance matrix).
    pub auxiliary: Option<String>,
    /// `null` when the file is auxiliary or the header could not be read.
    pub fit: Option<FitReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RepoFiles {
    pub repo: String,
    /// From the header of the default variant; the KV cache per token is the same for every quantization.
    pub summary: Option<ModelSummary>,
    /// Why there is no summary, and so no hardware check.
    pub summary_error: Option<String>,
    pub context_length: u32,
    pub kv_type: KvType,
    /// Where a downloaded file would compute on this machine; the hardware check is for that.
    pub compute: Compute,
    pub hardware: HwSnapshot,
    pub variants: Vec<FileRow>,
}

impl RepoFiles {
    /// The rows again for another context length or hardware state, without asking Hugging Face.
    pub fn refit(&mut self, context_length: u32, hardware: HwSnapshot) {
        self.context_length = context_length;
        self.hardware = hardware;
        for row in &mut self.variants {
            row.fit = match (&self.summary, &row.auxiliary) {
                (Some(s), None) => Some(estimate_on(self.compute, s, row.size_bytes, context_length, self.kv_type, &self.hardware)),
                _ => None,
            };
        }
    }
}

pub async fn files(ctx: &Ctx, args: FilesArgs) -> Result<RepoFiles, CmdError> {
    let context_length = args.context_length.unwrap_or(llmc_engine::DEFAULT_CONTEXT);
    check_context(context_length)?;
    let kv_type = parse_kv(args.kv.as_deref())?;
    llmc_hub::validate_repo(&args.repo).map_err(|e| CmdError::invalid(e.to_string()))?;
    let variants = ctx.hub.variants(&args.repo).await.map_err(|e| CmdError::failed(e.to_string()))?;
    if variants.is_empty() {
        return Err(CmdError::not_found(format!("{} has no GGUF files", args.repo)));
    }
    let header = match llmc_hub::pick_variant(&variants, None, None).ok().and_then(|v| v.files.first().map(|f| f.path.clone())) {
        Some(path) => ctx.hub.remote_header(&args.repo, &path).await.map(|h| h.summary()).map_err(|e| e.to_string()),
        None => Err("the repo has no model file".to_string()),
    };
    let (summary, summary_error) = match header {
        Ok(s) => (Some(s), None),
        Err(e) => (None, Some(e)),
    };
    let rows = variants
        .iter()
        .map(|v| FileRow {
            quant: v.quant.clone(),
            files: v.files.iter().map(|f| f.path.clone()).collect(),
            size_bytes: v.total_size(),
            auxiliary: v.auxiliary.clone(),
            fit: None,
        })
        .collect();
    let hardware = hw_snapshot().await?;
    let compute = local_compute(ctx, &hardware).await;
    let mut out = RepoFiles { repo: args.repo, summary, summary_error, context_length, kv_type, compute, hardware: hardware.clone(), variants: rows };
    out.refit(context_length, hardware);
    Ok(out)
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PullArgs {
    pub repo: String,
    /// The quantization, e.g. Q4_K_M (the default; otherwise the next smaller one).
    #[serde(default)]
    pub quant: Option<String>,
    /// The exact file in the repo.
    #[serde(default)]
    pub file: Option<String>,
    /// Download even when the hardware check says the model is too large.
    #[serde(default)]
    pub force: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct PullResult {
    /// The model's name for `chat.send`, `backend/id`.
    pub model: String,
    pub files: Vec<PathBuf>,
    pub quant: Option<String>,
    pub size_bytes: u64,
    pub fit: FitReport,
}

/// What `hub.pull` is about to download, for a caller that shows it before the bytes flow.
#[derive(Debug, Clone, Serialize)]
pub struct PullPlan {
    pub variant: Variant,
    pub summary: ModelSummary,
    pub fit: FitReport,
}

/// Picks the variant and runs the hardware check, without downloading.
pub async fn pull_plan(ctx: &Ctx, args: &PullArgs) -> Result<PullPlan, CmdError> {
    if args.quant.is_some() && args.file.is_some() {
        return Err(CmdError::invalid("quant and file exclude each other"));
    }
    llmc_hub::validate_repo(&args.repo).map_err(|e| CmdError::invalid(e.to_string()))?;
    let variants = ctx.hub.variants(&args.repo).await.map_err(|e| CmdError::failed(e.to_string()))?;
    let variant = llmc_hub::pick_variant(&variants, args.quant.as_deref(), args.file.as_deref()).map_err(CmdError::not_found)?;
    let Some(first) = variant.files.first() else {
        return Err(CmdError::not_found(format!("{} has no files", args.repo)));
    };
    let header =
        ctx.hub.remote_header(&args.repo, &first.path).await.map_err(|e| CmdError::failed(format!("the GGUF header cannot be read: {e}")))?;
    let summary = header.summary();
    let hw = hw_snapshot().await?;
    let compute = local_compute(ctx, &hw).await;
    let fit = estimate_on(compute, &summary, variant.total_size(), llmc_engine::DEFAULT_CONTEXT, KvType::default(), &hw);
    Ok(PullPlan { variant, summary, fit })
}

/// Downloads what a plan names. Progress goes to [`Ctx::progress`] as [`Progress::Bytes`], over all files.
pub async fn pull_planned(ctx: &Ctx, plan: PullPlan, force: bool) -> Result<PullResult, CmdError> {
    let PullPlan { variant, fit, .. } = plan;
    if fit.verdict == Verdict::TooLarge && !force {
        return Err(CmdError::new(
            ErrorKind::Unsupported,
            "the model does not fit into the memory of this computer; pass force to download it anyway",
        ));
    }
    let total = variant.total_size();
    let mut before = 0u64;
    let mut done = Vec::new();
    for f in &variant.files {
        let dest = llmc_hub::local_path(&variant.repo, &f.path).map_err(CmdError::invalid)?;
        // The nearest folder that exists decides whether the destination may be written.
        ctx.writable(&dest)?;
        let name = dest.file_name().map(|n| n.to_string_lossy().into_owned());
        let base = before;
        let path = ctx
            .hub
            .download(&variant.repo, f, &dest, |have, _| {
                ctx.report(Progress::Bytes { done: base + have, total: Fact::known(total), note: name.clone() });
            })
            .await
            .map_err(|e| CmdError::failed(format!("the download of {} failed: {e}", f.path)))?;
        before += f.size;
        done.push(path);
    }
    let Some(first) = done.first() else {
        return Err(CmdError::not_found("the variant has no files"));
    };
    let model = format!("{}/{}", llmc_engine::NATIVE, llmc_hub::model_id(first));
    Ok(PullResult { model, files: done, quant: variant.quant, size_bytes: total, fit })
}

pub async fn pull(ctx: &Ctx, args: PullArgs) -> Result<PullResult, CmdError> {
    let plan = pull_plan(ctx, &args).await?;
    pull_planned(ctx, plan, args.force).await
}

command!(
    SearchCmd,
    "hub.search",
    "Search Hugging Face",
    "Searches GGUF models on Hugging Face, most downloaded first.",
    Effect::Network,
    schema::object(
        json!({
            "query": schema::string("Search text, e.g. qwen2.5 7b instruct"),
            "limit": schema::integer("Most hits to return (default 15)", 1, 100),
        }),
        &["query"]
    ),
    search
);

command!(
    FilesCmd,
    "hub.files",
    "Files of a repo",
    "The GGUF files of a Hugging Face repo, one row per quantization, each with a hardware check for the given context length.",
    Effect::Network,
    schema::object(
        json!({
            "repo": schema::string("The repo, e.g. bartowski/Qwen2.5-7B-Instruct-GGUF"),
            "context_length": schema::integer("Context length the hardware check assumes (default 8192)", 256, 1_048_576),
            "kv": schema::one_of("Data type of the KV cache (default f16)", &["f16", "q8_0", "q4_0"]),
        }),
        &["repo"]
    ),
    files
);

command!(
    PullCmd,
    "hub.pull",
    "Download a model",
    "Downloads a model from Hugging Face into the model folder: resumable, checked against its SHA-256. Refuses a model the hardware check calls too large unless force is set. Can take minutes and gigabytes.",
    Effect::Files,
    schema::object(
        json!({
            "repo": schema::string("The repo, e.g. bartowski/Qwen2.5-7B-Instruct-GGUF"),
            "quant": schema::string("The quantization, e.g. Q4_K_M (the default; otherwise the next smaller one)"),
            "file": schema::string("The exact file in the repo, instead of quant"),
            "force": schema::boolean("Download even when the model is too large for this machine"),
        }),
        &["repo"]
    ),
    pull
);
