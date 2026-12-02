//! `info` und `fit`: ein Modell finden (lokale Datei, lokales Modell oder
//! Hugging-Face-Repo), seinen GGUF-Kopf lesen und den Speicherbedarf schätzen.

use crate::ui;
use anyhow::{anyhow, bail, Context, Result};
use clap::Args;
use llmc_core::{human_bytes, Fact};
use llmc_gguf::{GgufHeader, KvType, ModelSummary};
use llmc_hub::{Hub, Variant};
use llmc_hw::{FitInput, FitReport, Verdict};
use serde::Serialize;
use std::path::PathBuf;

#[derive(Args)]
pub struct TargetArgs {
    /// GGUF-Datei, lokales Modell (z. B. llamacpp/name) oder Hugging-Face-Repo (besitzer/name)
    pub target: String,
    /// Bei einem Repo: Quantisierung wählen (Vorgabe: Q4_K_M)
    #[arg(long, conflicts_with = "file")]
    pub quant: Option<String>,
    /// Bei einem Repo: genaue Datei
    #[arg(long)]
    pub file: Option<String>,
}

#[derive(Args)]
pub struct FitArgs {
    /// Kontextlänge in Tokens
    #[arg(long, default_value_t = llmc_engine::DEFAULT_CONTEXT)]
    pub ctx: u32,
    /// Datentyp des KV-Caches: f16, q8_0, q4_0
    #[arg(long, default_value = "f16", value_parser = parse_kv)]
    pub kv: KvType,
}

fn parse_kv(s: &str) -> Result<KvType, String> {
    KvType::parse(s).ok_or_else(|| "erlaubt: f16, q8_0, q4_0".into())
}

pub enum Resolved {
    Local { path: PathBuf, header: GgufHeader, weights: u64 },
    Remote { variant: Variant, header: GgufHeader },
}

impl Resolved {
    pub fn header(&self) -> &GgufHeader {
        match self {
            Resolved::Local { header, .. } | Resolved::Remote { header, .. } => header,
        }
    }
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

const BACKENDS: [&str; 3] = ["llamacpp/", "ollama/", "lmstudio/"];

/// Wählt aus den Varianten eines Repos: genaue Datei, gewünschte
/// Quantisierung oder Q4_K_M, sonst die größte Variante darunter.
pub fn pick_variant(variants: &[Variant], quant: Option<&str>, file: Option<&str>) -> Result<Variant> {
    let models: Vec<&Variant> = variants.iter().filter(|v| v.auxiliary.is_none()).collect();
    if models.is_empty() {
        bail!("das Repo enthält keine GGUF-Modelldateien");
    }
    if let Some(f) = file {
        return models
            .iter()
            .find(|v| v.files.iter().any(|x| x.path == f || x.path.rsplit('/').next() == Some(f)))
            .map(|v| (*v).clone())
            .ok_or_else(|| anyhow!("Datei {f:?} nicht im Repo – `llmcraft-cli files {}` zeigt alle", variants[0].repo));
    }
    let want = quant.unwrap_or("Q4_K_M").to_ascii_uppercase();
    if let Some(v) = models.iter().find(|v| v.quant.as_deref().map(str::to_ascii_uppercase).as_deref() == Some(&want)) {
        return Ok((*v).clone());
    }
    if quant.is_some() {
        let have: Vec<String> = models.iter().filter_map(|v| v.quant.clone()).collect();
        bail!("keine Variante {want} im Repo; vorhanden: {}", have.join(", "));
    }
    // Ohne Q4_K_M: die größte Variante, die nicht größer ist als ein Q4_K_M wäre
    // (≈ 60 % von Q8_0), sonst die kleinste.
    let q8 = models.iter().find(|v| v.quant.as_deref() == Some("Q8_0")).map(|v| v.total_size());
    let limit = q8.map(|s| s * 6 / 10);
    let pick = match limit {
        Some(l) => models.iter().filter(|v| v.total_size() <= l).max_by_key(|v| v.total_size()),
        None => None,
    }
    .or_else(|| models.iter().min_by_key(|v| v.total_size()));
    Ok((*pick.unwrap()).clone())
}

pub async fn resolve(t: &TargetArgs) -> Result<Resolved> {
    let path = PathBuf::from(&t.target);
    if path.is_file() {
        return local(path);
    }
    let is_backend_name = BACKENDS.iter().any(|p| t.target.starts_with(p));
    if !is_backend_name && llmc_hub::validate_repo(&t.target).is_ok() {
        let hub = Hub::new();
        let variants = hub.variants(&t.target).await?;
        let variant = pick_variant(&variants, t.quant.as_deref(), t.file.as_deref())?;
        let header = hub
            .remote_header(&variant.repo, &variant.files[0].path)
            .await
            .with_context(|| format!("Kopf von {} nicht lesbar", variant.display_name()))?;
        return Ok(Resolved::Remote { variant, header });
    }
    let engine = llmc_engine::Engine::with_defaults();
    let entry = engine.resolve(&t.target).await.map_err(|e| anyhow!(e))?;
    match entry.path {
        Some(p) => local(p),
        None => bail!(
            "{} wird von {} verwaltet; dessen Datei kann llmcraft-cli nicht lesen. \
             Mit einer GGUF-Datei oder einem Hugging-Face-Repo geht es.",
            entry.full_name(),
            entry.backend
        ),
    }
}

fn local(path: PathBuf) -> Result<Resolved> {
    let header = llmc_gguf::read_header_from_file(&path)
        .with_context(|| format!("{} nicht lesbar", path.display()))?
        .with_context(|| format!("{} ist keine lesbare GGUF-Datei", path.display()))?;
    let weights = llmc_engine::gguf_total_size(&path);
    Ok(Resolved::Local { path, header, weights })
}

fn row(label: &str, value: String) {
    println!("  {:<14}{value}", ui::dim(label));
}

fn fact_s(f: &Fact<String>) -> String {
    f.explain(|s| s.clone())
}

#[derive(Serialize)]
struct InfoJson<'a> {
    source: String,
    weights_bytes: u64,
    summary: &'a ModelSummary,
    metadata: &'a std::collections::BTreeMap<String, llmc_gguf::Value>,
}

pub async fn info(t: &TargetArgs, json: bool) -> Result<i32> {
    let r = resolve(t).await?;
    let s = r.header().summary();
    if json {
        ui::print_json(&InfoJson { source: r.source(), weights_bytes: r.weights(), summary: &s, metadata: &r.header().metadata })?;
        return Ok(0);
    }
    println!("{}", ui::bold(&s.name.show(|n| n.clone())));
    row("Quelle", r.source());
    row("Architektur", fact_s(&s.architecture));
    row("Größe", match (s.size_label.get(), s.parameters.get()) {
        (Some(l), Some(p)) => format!("{l} ({:.2} Mrd. Parameter)", *p as f64 / 1e9),
        (Some(l), None) => l.clone(),
        (None, Some(p)) => format!("{:.2} Mrd. Parameter", *p as f64 / 1e9),
        (None, None) => s.parameters.explain(|p| p.to_string()),
    });
    if let Some(e) = s.expert_count.get() {
        row("Experten", format!("{e} (aktiv: {})", s.expert_used_count));
    }
    row("Quantisierung", fact_s(&s.quantization));
    row("Dateigröße", human_bytes(r.weights()) + &if s.split_count > 1 { format!(" in {} Teilen", s.split_count) } else { String::new() });
    row("Kontext", s.context_length.explain(|c| format!("{c} Tokens")));
    row("Schichten", s.layers.explain(|v| v.to_string()));
    row("Köpfe", format!("{} (KV: {})", s.head_count, s.head_count_kv.explain(|v| v.to_string())));
    row("KV-Cache", s.kv_bytes_per_token_f16.explain(|b| format!("{} pro Token (f16)", human_bytes(*b as u64))));
    row("Chat-Vorlage", if s.has_chat_template { "vorhanden".into() } else { ui::yellow("fehlt – Chat nur mit eigener Vorlage") });
    row("Lizenz", fact_s(&s.license));
    Ok(0)
}

pub struct HwSnapshot {
    pub gpu_label: String,
    pub vram_free: Fact<u64>,
    pub ram_available: Fact<u64>,
}

pub fn hw_snapshot() -> HwSnapshot {
    let report = llmc_hw::gpus();
    let mem = llmc_hw::memory();
    match report.primary() {
        Some(g) => HwSnapshot {
            gpu_label: format!(
                "{}: {} frei von {}",
                g.name,
                g.vram_free_bytes().explain(|b| human_bytes(*b)),
                g.vram_total_bytes.show(|b| human_bytes(*b))
            ),
            vram_free: g.vram_free_bytes(),
            ram_available: mem.available_bytes,
        },
        None => HwSnapshot {
            gpu_label: format!("keine GPU erkannt ({})", report.note.clone().unwrap_or_default()),
            vram_free: Fact::unknown(format!("keine GPU erkannt: {}", report.note.unwrap_or_default())),
            ram_available: mem.available_bytes,
        },
    }
}

pub fn estimate(summary: &ModelSummary, weights: u64, fit: &FitArgs, hw: &HwSnapshot) -> FitReport {
    llmc_hw::estimate(&FitInput {
        weights_bytes: weights,
        kv_bytes_per_token: summary.kv_bytes_per_token(fit.kv),
        context_length: fit.ctx as u64,
        vram_free_bytes: hw.vram_free.clone(),
        ram_available_bytes: hw.ram_available.clone(),
    })
}

pub fn verdict_colored(v: Verdict) -> String {
    match v {
        Verdict::Fits => ui::green(v.label()),
        Verdict::Tight | Verdict::PartialCpu => ui::yellow(v.label()),
        Verdict::TooLarge => ui::red(v.label()),
        Verdict::NotEstimable => ui::dim(v.label()),
    }
}

#[derive(Serialize)]
struct FitJson {
    source: String,
    context_length: u32,
    kv_type: KvType,
    gpu: String,
    report: FitReport,
}

pub async fn fit(t: &TargetArgs, fit: &FitArgs, json: bool) -> Result<i32> {
    let r = resolve(t).await?;
    let s = r.header().summary();
    let hw = hw_snapshot();
    let rep = estimate(&s, r.weights(), fit, &hw);
    if json {
        ui::print_json(&FitJson { source: r.source(), context_length: fit.ctx, kv_type: fit.kv, gpu: hw.gpu_label, report: rep })?;
        return Ok(0);
    }
    let kv_name = format!("{:?}", fit.kv).to_ascii_lowercase();
    println!("{} {}", ui::bold(&s.name.show(|n| n.clone())), ui::dim(&format!("({})", s.quantization)));
    row("Quelle", r.source());
    row("Gewichte", human_bytes(rep.weights_bytes));
    row("KV-Cache", rep.kv_cache_bytes.explain(|b| format!("{} ({} Tokens, {kv_name})", human_bytes(*b), fit.ctx)));
    row("Puffer", rep.overhead_bytes.explain(|b| human_bytes(*b)));
    row("Gesamt", rep.total_bytes.explain(|b| human_bytes(*b)));
    row("GPU", hw.gpu_label.clone());
    row("Ergebnis", verdict_colored(rep.verdict));
    if let Some(reason) = &rep.reason {
        row("", ui::dim(reason));
    }
    if matches!(rep.verdict, Verdict::Tight | Verdict::PartialCpu | Verdict::TooLarge) {
        println!();
        println!("{}", ui::dim("Was hilft:"));
        if fit.ctx > 4096 {
            println!("{}", ui::dim(&format!("  · kürzerer Kontext, z. B. --ctx {}", fit.ctx / 2)));
        }
        if fit.kv == KvType::F16 {
            println!("{}", ui::dim("  · quantisierter KV-Cache: --kv q8_0 (halbiert den Cache)"));
        }
        println!("{}", ui::dim("  · kleinere Quantisierung (`llmcraft-cli files <repo>` zeigt alle)"));
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmc_hub::RemoteFile;

    fn v(name: &str, quant: &str, size: u64) -> Variant {
        Variant {
            repo: "a/b".into(),
            quant: Some(quant.into()),
            files: vec![RemoteFile { path: name.into(), size, sha256: None }],
            auxiliary: None,
        }
    }

    #[test]
    fn picks_q4_k_m_by_default_and_falls_back_sensibly() {
        let all = vec![v("a-Q8_0.gguf", "Q8_0", 100), v("a-Q4_K_M.gguf", "Q4_K_M", 60), v("a-Q2_K.gguf", "Q2_K", 30)];
        assert_eq!(pick_variant(&all, None, None).unwrap().quant.as_deref(), Some("Q4_K_M"));
        let no_q4 = vec![v("a-Q8_0.gguf", "Q8_0", 100), v("a-Q5_K_M.gguf", "Q5_K_M", 70), v("a-Q4_K_S.gguf", "Q4_K_S", 57)];
        assert_eq!(pick_variant(&no_q4, None, None).unwrap().quant.as_deref(), Some("Q4_K_S"));
        assert!(pick_variant(&all, Some("Q6_K"), None).is_err());
        assert_eq!(pick_variant(&all, None, Some("a-Q2_K.gguf")).unwrap().quant.as_deref(), Some("Q2_K"));
    }
}
