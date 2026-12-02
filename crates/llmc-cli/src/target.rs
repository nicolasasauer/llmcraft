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
