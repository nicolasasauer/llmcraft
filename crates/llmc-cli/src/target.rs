//! `info` und `fit`: Darstellung der Befehle `models.info` und `models.fit`
//! aus `llmc-commands`. Auflösen, Lesen und Schätzen liegen dort.

use crate::ui;
use anyhow::Result;
use clap::Args;
use llmc_commands::{Ctx, FitArgs as CmdFitArgs, InfoArgs};
use llmc_core::{human_bytes, Fact};
use llmc_gguf::KvType;
use llmc_hw::Verdict;

#[derive(Args)]
pub struct TargetArgs {
    /// GGUF-Datei, lokales Modell (z. B. llmcraft/name) oder Hugging-Face-Repo (besitzer/name)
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

impl TargetArgs {
    fn info_args(&self) -> InfoArgs {
        InfoArgs { target: self.target.clone(), quant: self.quant.clone(), file: self.file.clone() }
    }
}

fn row(label: &str, value: String) {
    println!("  {:<14}{value}", ui::dim(label));
}

fn fact_s(f: &Fact<String>) -> String {
    f.explain(|s| s.clone())
}

pub async fn info(t: &TargetArgs, json: bool) -> Result<i32> {
    let r = llmc_commands::info(&Ctx::with_defaults(), t.info_args()).await?;
    if json {
        ui::print_json(&r)?;
        return Ok(0);
    }
    let s = &r.summary;
    println!("{}", ui::bold(&s.name.show(|n| n.clone())));
    row("Quelle", r.source.clone());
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
    row("Dateigröße", human_bytes(r.weights_bytes) + &if s.split_count > 1 { format!(" in {} Teilen", s.split_count) } else { String::new() });
    row("Kontext", s.context_length.explain(|c| format!("{c} Tokens")));
    row("Schichten", s.layers.explain(|v| v.to_string()));
    row("Köpfe", format!("{} (KV: {})", s.head_count, s.head_count_kv.explain(|v| v.to_string())));
    row("KV-Cache", s.kv_bytes_per_token_f16.explain(|b| format!("{} pro Token (f16)", human_bytes(*b as u64))));
    row("Chat-Vorlage", if s.has_chat_template { "vorhanden".into() } else { ui::yellow("fehlt – Chat nur mit eigener Vorlage") });
    row("Lizenz", fact_s(&s.license));
    Ok(0)
}

pub fn verdict_colored(v: Verdict) -> String {
    match v {
        Verdict::Fits => ui::green(v.label()),
        Verdict::Tight | Verdict::PartialCpu => ui::yellow(v.label()),
        Verdict::TooLarge => ui::red(v.label()),
        Verdict::NotEstimable => ui::dim(v.label()),
    }
}

pub async fn fit(t: &TargetArgs, fit: &FitArgs, json: bool) -> Result<i32> {
    let args = CmdFitArgs { target: t.target.clone(), quant: t.quant.clone(), file: t.file.clone(), context_length: fit.ctx, kv: fit.kv };
    let r = llmc_commands::fit(&Ctx::with_defaults(), args).await?;
    if json {
        ui::print_json(&r)?;
        return Ok(0);
    }
    let (s, rep) = (&r.summary, &r.report);
    let kv_name = format!("{:?}", fit.kv).to_ascii_lowercase();
    println!("{} {}", ui::bold(&s.name.show(|n| n.clone())), ui::dim(&format!("({})", s.quantization)));
    row("Quelle", r.source.clone());
    row("Gewichte", human_bytes(rep.weights_bytes));
    row("KV-Cache", rep.kv_cache_bytes.explain(|b| format!("{} ({} Tokens, {kv_name})", human_bytes(*b), fit.ctx)));
    row("Puffer", rep.overhead_bytes.explain(|b| human_bytes(*b)));
    row("Gesamt", rep.total_bytes.explain(|b| human_bytes(*b)));
    row("GPU", r.hardware.gpu_label.clone());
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
    use llmc_hub::{pick_variant, RemoteFile, Variant};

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
