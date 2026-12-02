//! `model.plan` and `model.optimize`: what a model will need with given
//! settings, before it is loaded, and the settings that use this computer best.
//!
//! The plan is honest about where the model computes. The built-in engine
//! computes on the CPU; the graphics card is used by llama-server, Ollama and
//! LM Studio. `model.optimize` therefore moves a model to llama-server when
//! that runs the same file on the GPU, and then picks the longest context that
//! still fits entirely into graphics memory.

use crate::fit::{Compute, HwSnapshot, check_context, estimate_on, hw_snapshot};
use crate::{CmdError, Ctx, Effect, command, schema};
use llmc_core::{Fact, GpuMode};
use llmc_engine::{ModelEntry, NATIVE};
use llmc_gguf::{KvType, ModelSummary};
use llmc_hw::{FitInput, FitReport, Verdict};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Context lengths the optimizer tries, the longest first.
const LADDER: [u32; 5] = [32768, 16384, 8192, 4096, 2048];
/// On the CPU a long context makes every answer slow to start; the optimizer stops here.
const CPU_CONTEXT_CAP: u32 = 8192;

/// Something the user should know about a plan. The interfaces translate these.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanNote {
    /// No graphics card was found, so the model computes on the CPU.
    NoGpuFound,
    /// The built-in engine computes on the CPU, whatever the GPU setting says.
    BuiltInEngineIsCpuOnly,
    /// The same file can run on the graphics card through llama-server (`llamacpp/…`).
    SameModelOnGpuAvailable,
    /// There is a graphics card but no backend that uses it; installing llama-server would.
    GpuBackendMissing,
    /// The GPU setting is off, so the model computes on the CPU although a graphics card is there.
    GpuTurnedOff,
    /// LM Studio takes context and GPU only when it loads a model; it refuses them per request.
    SettingsOnlyApplyOnLoad,
    /// The backend does not expose the model file, so only its size is known.
    SizeOnlyEstimate,
    /// The context asked for is longer than the model was trained for.
    ContextAboveModelMaximum,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanArgs {
    /// `backend/id` or a unique name.
    pub model: String,
    /// Context length in tokens; left out, the default (8192).
    #[serde(default)]
    pub context_length: Option<u32>,
    #[serde(default)]
    pub gpu: GpuMode,
}

/// What a model needs with given settings.
#[derive(Debug, Clone, Serialize)]
pub struct LoadPlan {
    /// The resolved name, `backend/id`.
    pub model: String,
    pub backend: String,
    pub compute: Compute,
    pub context_length: u32,
    /// The longest context the model supports.
    pub context_max: Fact<u64>,
    /// Weights, KV cache, buffers and their sum, against the memory `compute` uses.
    pub report: FitReport,
    pub hardware: HwSnapshot,
    pub notes: Vec<PlanNote>,
}

impl LoadPlan {
    /// Free memory of the kind the model computes in.
    pub fn free_bytes(&self) -> &Fact<u64> {
        match self.compute {
            Compute::Gpu => &self.hardware.vram_free,
            Compute::Cpu => &self.hardware.ram_available,
        }
    }
}

/// What is known about a model's file.
struct Facts {
    weights: u64,
    summary: Option<ModelSummary>,
}

async fn facts(entry: &ModelEntry) -> Facts {
    let Some(path) = entry.path.clone() else {
        return Facts { weights: entry.disk_bytes.get().copied().unwrap_or(0), summary: None };
    };
    let read = tokio::task::spawn_blocking(move || {
        let summary = llmc_gguf::read_header_from_file(&path).ok().and_then(Result::ok).map(|h| h.summary());
        (llmc_engine::gguf_total_size(&path), summary)
    })
    .await;
    match read {
        Ok((weights, summary)) => Facts { weights, summary },
        Err(_) => Facts { weights: entry.disk_bytes.get().copied().unwrap_or(0), summary: None },
    }
}

/// The same file under llama-server, which can use the graphics card.
fn gpu_twin<'a>(entry: &ModelEntry, all: &'a [ModelEntry]) -> Option<&'a ModelEntry> {
    let path = entry.path.as_ref()?;
    all.iter().find(|m| m.backend == "llamacpp" && m.path.as_ref() == Some(path))
}

fn report_for(compute: Compute, facts: &Facts, context_length: u32, hw: &HwSnapshot) -> FitReport {
    match &facts.summary {
        Some(s) => estimate_on(compute, s, facts.weights, context_length, KvType::default(), hw),
        None => {
            let input = FitInput {
                weights_bytes: facts.weights,
                kv_bytes_per_token: Fact::unknown("the backend does not expose the model file"),
                context_length: context_length as u64,
                vram_free_bytes: hw.vram_free.clone(),
                ram_available_bytes: hw.ram_available.clone(),
            };
            match compute {
                Compute::Gpu => llmc_hw::estimate(&input),
                Compute::Cpu => llmc_hw::estimate_cpu(&input),
            }
        }
    }
}

fn build(entry: &ModelEntry, all: &[ModelEntry], facts: &Facts, context_length: u32, gpu: GpuMode, hw: HwSnapshot) -> LoadPlan {
    let mut notes = Vec::new();
    let compute = if hw.gpu.is_none() {
        notes.push(PlanNote::NoGpuFound);
        Compute::Cpu
    } else if entry.backend == NATIVE {
        notes.push(PlanNote::BuiltInEngineIsCpuOnly);
        notes.push(if gpu_twin(entry, all).is_some() { PlanNote::SameModelOnGpuAvailable } else { PlanNote::GpuBackendMissing });
        Compute::Cpu
    } else if gpu == GpuMode::Off {
        notes.push(PlanNote::GpuTurnedOff);
        Compute::Cpu
    } else {
        Compute::Gpu
    };
    if entry.backend == "lmstudio" {
        notes.push(PlanNote::SettingsOnlyApplyOnLoad);
    }
    if facts.summary.is_none() {
        notes.push(PlanNote::SizeOnlyEstimate);
    }
    let context_max = match &facts.summary {
        Some(s) => s.context_length.clone(),
        None => entry.context_length.clone(),
    };
    if context_max.get().is_some_and(|&max| context_length as u64 > max) {
        notes.push(PlanNote::ContextAboveModelMaximum);
    }
    let report = report_for(compute, facts, context_length, &hw);
    LoadPlan { model: entry.full_name(), backend: entry.backend.to_string(), compute, context_length, context_max, report, hardware: hw, notes }
}

pub async fn plan(ctx: &Ctx, args: PlanArgs) -> Result<LoadPlan, CmdError> {
    let context_length = args.context_length.unwrap_or(llmc_engine::DEFAULT_CONTEXT);
    check_context(context_length)?;
    let entry = ctx.engine.resolve(&args.model).await.map_err(CmdError::not_found)?;
    let all = ctx.engine.list().await.models;
    let facts = facts(&entry).await;
    let hw = hw_snapshot().await?;
    Ok(build(&entry, &all, &facts, context_length, args.gpu, hw))
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptimizeArgs {
    /// `backend/id` or a unique name.
    pub model: String,
}

/// The settings that use this computer best for a model.
#[derive(Debug, Clone, Serialize)]
pub struct Optimized {
    /// The model to use: the one asked for, or the same file under a backend that uses the graphics card.
    pub model: String,
    /// Whether `model` is another backend than the one asked for.
    pub backend_changed: bool,
    /// The context length to set; `null` leaves it to the backend (LM Studio).
    pub context_length: Option<u32>,
    pub gpu: GpuMode,
    /// What these settings need.
    pub plan: LoadPlan,
}

/// The longest context of the ladder that fits, and whether it fits entirely.
fn pick_context(compute: Compute, facts: &Facts, hw: &HwSnapshot, max: Option<u64>) -> (u32, bool) {
    let cap = match compute {
        Compute::Gpu => u32::MAX,
        Compute::Cpu => CPU_CONTEXT_CAP,
    };
    let mut steps: Vec<u32> = LADDER.iter().copied().filter(|&c| c <= cap && max.is_none_or(|m| c as u64 <= m)).collect();
    // A model with a shorter context than the ladder's shortest step gets all of its own.
    if let (true, Some(m)) = (steps.is_empty(), max) {
        steps.push(m.clamp(256, cap as u64) as u32);
    }
    let verdict = |c: u32| report_for(compute, facts, c, hw).verdict;
    if let Some(&c) = steps.iter().find(|&&c| verdict(c) == Verdict::Fits) {
        return (c, true);
    }
    if let Some(&c) = steps.iter().find(|&&c| verdict(c) == Verdict::Tight) {
        return (c, true);
    }
    // Nothing fits entirely: the shortest context leaves the most room for the weights.
    (steps.last().copied().unwrap_or(LADDER[LADDER.len() - 1]), false)
}

pub async fn optimize(ctx: &Ctx, args: OptimizeArgs) -> Result<Optimized, CmdError> {
    let asked = ctx.engine.resolve(&args.model).await.map_err(CmdError::not_found)?;
    let all = ctx.engine.list().await.models;
    let hw = hw_snapshot().await?;

    // The graphics card first: the same file under llama-server, if that is there.
    let entry = match (hw.gpu.is_some() && asked.backend == NATIVE, gpu_twin(&asked, &all)) {
        (true, Some(twin)) => twin.clone(),
        _ => asked.clone(),
    };
    let facts = facts(&entry).await;
    let on_gpu = hw.gpu.is_some() && entry.backend != NATIVE;
    let compute = if on_gpu { Compute::Gpu } else { Compute::Cpu };

    let (context_length, gpu) = if entry.backend == "lmstudio" {
        // LM Studio refuses both per request; its own load settings decide.
        (None, GpuMode::Auto)
    } else if facts.summary.is_none() {
        // Without the file's header there is nothing to compute a context from.
        (Some(llmc_engine::DEFAULT_CONTEXT), if on_gpu { GpuMode::Max } else { GpuMode::Auto })
    } else {
        let max = facts.summary.as_ref().and_then(|s| s.context_length.get().copied());
        let (context, fits) = pick_context(compute, &facts, &hw, max);
        // Everything on the graphics card when it fits; otherwise the backend puts as many layers there as fit.
        (Some(context), if on_gpu && fits { GpuMode::Max } else { GpuMode::Auto })
    };
    let plan = build(&entry, &all, &facts, context_length.unwrap_or(llmc_engine::DEFAULT_CONTEXT), gpu, hw);
    Ok(Optimized { model: entry.full_name(), backend_changed: entry.backend != asked.backend, context_length, gpu, plan })
}

command!(
    PlanCmd,
    "model.plan",
    "Resource use",
    "What a model needs with given settings, before it is loaded: where it computes (graphics card or CPU), weights, KV cache and buffers, the sum against the free memory of that kind, and a verdict. Notes say what limits it, e.g. that the built-in engine computes on the CPU.",
    Effect::Read,
    schema::object(
        json!({
            "model": schema::string("backend/id or a unique name, see models.list"),
            "context_length": schema::integer("Context length in tokens (default 8192)", 256, 1_048_576),
            "gpu": schema::one_of("How much of the model goes to the GPU", &["auto", "max", "off"]),
        }),
        &["model"]
    ),
    plan
);

command!(
    OptimizeCmd,
    "model.optimize",
    "Best settings for this computer",
    "Picks the settings that use this computer best for a model: the backend that runs the file on the graphics card if there is one, everything on the GPU when it fits, and the longest context that still fits. Changes nothing; returns the model name, context length and GPU setting to use, with their plan.",
    Effect::Read,
    schema::object(json!({"model": schema::string("backend/id or a unique name, see models.list")}), &["model"]),
    optimize
);

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn hw(vram_free: Option<u64>, ram: u64) -> HwSnapshot {
        HwSnapshot {
            gpu: vram_free.map(|_| "Test GPU".to_string()),
            vram_total: Fact::from_option(vram_free, "no GPU"),
            vram_free: Fact::from_option(vram_free, "no GPU"),
            ram_available: Fact::known(ram),
        }
    }

    /// An 8B model at Q4: about 5 GiB of weights, 128 KiB of KV cache per token.
    fn facts() -> Facts {
        let header = llmc_gguf::GgufHeader { version: 3, metadata: Default::default(), tensors: Vec::new(), header_len: 0 };
        let mut summary = header.summary();
        summary.kv_bytes_per_token_f16 = Fact::known(131_072.0);
        Facts { weights: 5 * GIB, summary: Some(summary) }
    }

    #[test]
    fn more_graphics_memory_allows_a_longer_context() {
        let (small, small_fits) = pick_context(Compute::Gpu, &facts(), &hw(Some(8 * GIB), 32 * GIB), None);
        let (large, large_fits) = pick_context(Compute::Gpu, &facts(), &hw(Some(24 * GIB), 32 * GIB), None);
        assert!(small_fits && large_fits);
        assert!(large > small);
    }

    #[test]
    fn the_context_never_exceeds_what_the_model_supports() {
        let (context, _) = pick_context(Compute::Gpu, &facts(), &hw(Some(48 * GIB), 64 * GIB), Some(4096));
        assert!(context <= 4096);
    }

    #[test]
    fn a_model_with_a_very_short_context_gets_all_of_it_and_no_more() {
        let (context, fits) = pick_context(Compute::Cpu, &facts(), &hw(None, 64 * GIB), Some(512));
        assert_eq!(context, 512);
        assert!(fits);
    }

    #[test]
    fn a_model_too_large_for_the_card_is_reported_as_not_fitting() {
        let (_, fits) = pick_context(Compute::Gpu, &facts(), &hw(Some(4 * GIB), 32 * GIB), None);
        assert!(!fits);
    }
}
