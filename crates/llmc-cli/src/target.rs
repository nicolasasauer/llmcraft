//! `info` und `fit`: ein Modell finden (lokale Datei, lokales Modell oder
//! Hugging-Face-Repo), seinen GGUF-Kopf lesen und den Speicherbedarf schätzen.

use crate::ui;
use anyhow::Result;
use clap::Args;
use llmc_commands::{Ctx, HwSnapshot};
use llmc_core::{Fact, human_bytes};
use llmc_gguf::KvType;
use llmc_hw::Verdict;
use llmc_l10n::{fp, t};

#[derive(Args)]
pub struct TargetArgs {
    /// A GGUF file, a local model (e.g. llmcraft/name) or a Hugging Face repo (owner/name)
    pub target: String,
    /// For a repo: the quantization (default: Q4_K_M)
    #[arg(long, conflicts_with = "file")]
    pub quant: Option<String>,
    /// For a repo: the exact file
    #[arg(long)]
    pub file: Option<String>,
}

#[derive(Args)]
pub struct FitArgs {
    /// Context length in tokens
    #[arg(long, default_value_t = llmc_engine::DEFAULT_CONTEXT)]
    pub ctx: u32,
    /// Data type of the KV cache: f16, q8_0, q4_0
    #[arg(long, default_value = "f16", value_parser = ["f16", "q8_0", "q4_0"])]
    pub kv: String,
}

/// Die Inferenz-GPU mit ihrem freien Speicher, als eine Zeile.
pub fn gpu_label(hw: &HwSnapshot) -> String {
    match llmc_commands::fit::gpu_line(hw) {
        Some((gpu, free, total)) => fp("{gpu}: {free} free of {total}", &[("gpu", &gpu), ("free", &free), ("total", &total)]),
        None => fp("no GPU found ({reason})", &[("reason", hw.vram_free.note.as_deref().unwrap_or_default())]),
    }
}

pub fn verdict_colored(v: Verdict) -> String {
    let label = t(v.label());
    match v {
        Verdict::Fits => ui::green(label),
        Verdict::Tight | Verdict::PartialCpu => ui::yellow(label),
        Verdict::TooLarge => ui::red(label),
        Verdict::NotEstimable => ui::dim(label),
    }
}

fn row(label: &str, value: String) {
    println!("  {:<16}{value}", ui::dim(label));
}

fn fact_s(f: &Fact<String>) -> String {
    f.explain(|s| s.clone())
}

fn billions(p: u64) -> String {
    fp("{n} billion parameters", &[("n", &format!("{:.2}", p as f64 / 1e9))])
}

pub async fn info(ctx: &Ctx, a: TargetArgs, json: bool) -> Result<i32> {
    let r = llmc_commands::info(ctx, llmc_commands::TargetArgs { target: a.target, quant: a.quant, file: a.file }).await?;
    if json {
        ui::print_json(&r)?;
        return Ok(0);
    }
    let s = &r.summary;
    println!("{}", ui::bold(&s.name.show(|n| n.clone())));
    row(t("Source"), r.source.clone());
    row(t("Architecture"), fact_s(&s.architecture));
    row(
        t("Size"),
        match (s.size_label.get(), s.parameters.get()) {
            (Some(l), Some(p)) => format!("{l} ({})", billions(*p)),
            (Some(l), None) => l.clone(),
            (None, Some(p)) => billions(*p),
            (None, None) => s.parameters.explain(|p| p.to_string()),
        },
    );
    if let Some(e) = s.expert_count.get() {
        row(t("Experts"), fp("{n} (active: {active})", &[("n", &e.to_string()), ("active", &s.expert_used_count.to_string())]));
    }
    row(t("Quantization"), fact_s(&s.quantization));
    let mut size = human_bytes(r.weights_bytes);
    if s.split_count > 1 {
        size.push(' ');
        size.push_str(&fp("in {n} parts", &[("n", &s.split_count.to_string())]));
    }
    row(t("File size"), size);
    row(t("Context"), s.context_length.explain(|c| fp("{n} tokens", &[("n", &c.to_string())])));
    row(t("Layers"), s.layers.explain(|v| v.to_string()));
    row(t("Heads"), format!("{} (KV: {})", s.head_count, s.head_count_kv.explain(|v| v.to_string())));
    row(t("KV cache"), s.kv_bytes_per_token_f16.explain(|b| fp("{size} per token (f16)", &[("size", &human_bytes(*b as u64))])));
    row(t("Chat template"), if s.has_chat_template { t("present").into() } else { ui::yellow(t("missing – chat only with your own template")) });
    row(t("Licence"), fact_s(&s.license));
    Ok(0)
}

pub async fn fit(ctx: &Ctx, a: TargetArgs, f: FitArgs, json: bool) -> Result<i32> {
    let args = llmc_commands::FitArgs { target: a.target, quant: a.quant, file: a.file, context_length: Some(f.ctx), kv: Some(f.kv.clone()) };
    // Kopf und Schätzung in einem Befehl; den Namen liefert `model.info` aus demselben Kopf.
    let info =
        llmc_commands::info(ctx, llmc_commands::TargetArgs { target: args.target.clone(), quant: args.quant.clone(), file: args.file.clone() })
            .await?;
    let r = llmc_commands::fit(ctx, args).await?;
    if json {
        ui::print_json(&r)?;
        return Ok(0);
    }
    let rep = &r.report;
    println!("{} {}", ui::bold(&info.summary.name.show(|n| n.clone())), ui::dim(&format!("({})", info.summary.quantization)));
    row(t("Source"), r.source.clone());
    row(t("Weights"), human_bytes(rep.weights_bytes));
    row(
        t("KV cache"),
        rep.kv_cache_bytes
            .explain(|b| fp("{size} ({n} tokens, {kv})", &[("size", &human_bytes(*b)), ("n", &r.context_length.to_string()), ("kv", &f.kv)])),
    );
    row(t("Buffers"), rep.overhead_bytes.explain(|b| human_bytes(*b)));
    row(t("Total"), rep.total_bytes.explain(|b| human_bytes(*b)));
    row(t("Computes on"), compute_label(r.compute).to_string());
    row(t("GPU"), gpu_label(&r.hardware));
    row(t("Result"), verdict_colored(rep.verdict));
    if let Some(reason) = &rep.reason {
        row("", ui::dim(reason));
    }
    if matches!(rep.verdict, Verdict::Tight | Verdict::PartialCpu | Verdict::TooLarge) {
        println!();
        println!("{}", ui::dim(t("What helps:")));
        if r.context_length > 4096 {
            println!("{}", ui::dim(&fp("  · a shorter context, e.g. --ctx {n}", &[("n", &(r.context_length / 2).to_string())])));
        }
        if r.kv_type == KvType::F16 {
            println!("{}", ui::dim(t("  · a quantized KV cache: --kv q8_0 (halves the cache)")));
        }
        println!("{}", ui::dim(t("  · a smaller quantization (`llmcraft-cli files <repo>` shows all)")));
    }
    Ok(0)
}

/// Wo ein Modell rechnet, als Wort.
pub fn compute_label(c: llmc_commands::Compute) -> &'static str {
    match c {
        llmc_commands::Compute::Gpu => t("graphics card"),
        llmc_commands::Compute::Cpu => t("CPU"),
    }
}

/// Ein Hinweis zu einem Plan, als Satz.
pub fn note_text(n: llmc_commands::PlanNote) -> &'static str {
    use llmc_commands::PlanNote as N;
    match n {
        N::NoGpuFound => t("No graphics card was found, so the model computes on the CPU."),
        N::BuiltInEngineIsCpuOnly => t("The built-in engine computes on the CPU. The graphics card is used by llama-server, Ollama and LM Studio."),
        N::SameModelOnGpuAvailable => t("The same file can run on the graphics card through llama-server. “Optimize” switches to it."),
        N::GpuBackendMissing => t("To use the graphics card, install llama-server; System says where to put it."),
        N::GpuTurnedOff => t("The graphics card is switched off in the settings, so the model computes on the CPU."),
        N::SettingsOnlyApplyOnLoad => t("LM Studio takes context and GPU only when it loads a model; set them there."),
        N::SizeOnlyEstimate => t("This backend does not expose the model file, so only its size is known and the total cannot be estimated."),
        N::ContextAboveModelMaximum => t("The context is longer than the model supports."),
    }
}

fn plan_rows(p: &llmc_commands::LoadPlan) {
    let rep = &p.report;
    row(t("Computes on"), compute_label(p.compute).to_string());
    row(t("Context"), fp("{n} tokens", &[("n", &p.context_length.to_string())]));
    row(t("Weights"), human_bytes(rep.weights_bytes));
    row(t("KV cache"), rep.kv_cache_bytes.explain(|b| human_bytes(*b)));
    row(t("Buffers"), rep.overhead_bytes.explain(|b| human_bytes(*b)));
    row(t("Total"), rep.total_bytes.explain(|b| human_bytes(*b)));
    row(t("Free"), p.free_bytes().explain(|b| human_bytes(*b)));
    row(t("Result"), verdict_colored(rep.verdict));
    if let Some(reason) = &rep.reason {
        row("", ui::dim(reason));
    }
    for n in &p.notes {
        println!("  {}", ui::dim(&format!("· {}", note_text(*n))));
    }
}

/// `plan`: was ein Modell mit diesen Einstellungen braucht, bevor es geladen wird.
pub async fn plan(ctx: &Ctx, model: String, context_length: Option<u32>, gpu: llmc_core::GpuMode, json: bool) -> Result<i32> {
    let p = llmc_commands::plan(ctx, llmc_commands::PlanArgs { model, context_length, gpu }).await?;
    if json {
        ui::print_json(&p)?;
        return Ok(0);
    }
    println!("{}", ui::bold(&p.model));
    plan_rows(&p);
    Ok(0)
}

/// `optimize`: die Einstellungen, die diesen Rechner für ein Modell am besten nutzen.
pub async fn optimize(ctx: &Ctx, model: String, json: bool) -> Result<i32> {
    let o = llmc_commands::optimize(ctx, llmc_commands::OptimizeArgs { model }).await?;
    if json {
        ui::print_json(&o)?;
        return Ok(0);
    }
    println!("{}", ui::bold(&o.model));
    if o.backend_changed {
        println!("  {}", ui::green(t("Switched to the backend that runs this file on the graphics card.")));
    }
    plan_rows(&o.plan);
    println!();
    let mut run = format!("llmcraft-cli run {}", o.model);
    if let Some(c) = o.context_length {
        run.push_str(&format!(" --ctx {c}"));
    }
    run.push_str(&format!(" --gpu {}", format!("{:?}", o.gpu).to_lowercase()));
    println!("{}", ui::dim(&fp("Start with: {command}", &[("command", &run)])));
    Ok(0)
}

/// `starters`: Modelle für den Einstieg, bewertet für diesen Rechner.
pub async fn starters(ctx: &Ctx, json: bool) -> Result<i32> {
    let s = llmc_commands::starters(ctx, Default::default()).await?;
    if json {
        ui::print_json(&s)?;
        return Ok(0);
    }
    println!(
        "{}",
        ui::dim(&fp("Rated for the {compute} of this computer · {gpu}", &[("compute", compute_label(s.compute)), ("gpu", &gpu_label(&s.hardware))]))
    );
    println!();
    let rows: Vec<Vec<String>> = s
        .models
        .iter()
        .map(|e| {
            vec![
                e.starter.name.to_string(),
                format!("~{}", human_bytes(e.starter.approx_bytes)),
                verdict_colored(e.verdict),
                if e.recommended { ui::green(t("recommended")) } else { String::new() },
                format!("llmcraft-cli pull {}", e.starter.repo),
            ]
        })
        .collect();
    ui::table(&[t("Model"), t("Size"), t("Fits?"), "", t("Download")], &rows);
    Ok(0)
}
