//! `models.info` und `models.fit`: Metadaten einer GGUF-Datei lesen und
//! schätzen, ob das Modell bei gegebenem Kontext in den Speicher passt.
//! Ziel ist eine GGUF-Datei, ein lokales Modell oder ein Hugging-Face-Repo;
//! bei einem Repo wird nur der Kopf per HTTP-Range gelesen, ohne Download.

use crate::target::{self, check_context, HwSnapshot};
use crate::{command, schema, CmdError, Ctx, Effect};
use llmc_gguf::{KvType, ModelSummary};
use llmc_hw::FitReport;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn default_context() -> u32 {
    llmc_engine::DEFAULT_CONTEXT
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InfoArgs {
    /// GGUF-Datei, lokales Modell (`backend/id`) oder Hugging-Face-Repo (`besitzer/name`).
    pub target: String,
    /// Bei einem Repo: Quantisierung (Vorgabe Q4_K_M, sonst die nächstkleinere).
    #[serde(default)]
    pub quant: Option<String>,
    /// Bei einem Repo: genaue Datei.
    #[serde(default)]
    pub file: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InfoResult {
    /// Pfad oder `repo/datei (Hugging Face)`.
    pub source: String,
    /// Größe aller Gewichtsdateien.
    pub weights_bytes: u64,
    pub summary: ModelSummary,
    /// Alle Metadaten des GGUF-Kopfes (ohne Tensorliste).
    pub metadata: BTreeMap<String, llmc_gguf::Value>,
}

pub async fn info(ctx: &Ctx, args: InfoArgs) -> Result<InfoResult, CmdError> {
    let r = target::resolve(ctx, &args.target, args.quant.as_deref(), args.file.as_deref()).await?;
    Ok(InfoResult {
        source: r.source(),
        weights_bytes: r.weights(),
        summary: r.header().summary(),
        metadata: r.header().metadata.clone(),
    })
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FitArgs {
    /// Wie bei [`InfoArgs::target`].
    pub target: String,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub file: Option<String>,
    /// Kontextlänge in Tokens (Vorgabe 8192).
    #[serde(default = "default_context")]
    pub context_length: u32,
    /// Datentyp des KV-Caches.
    #[serde(default)]
    pub kv: KvType,
}

impl Default for FitArgs {
    fn default() -> Self {
        Self { target: String::new(), quant: None, file: None, context_length: default_context(), kv: KvType::default() }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct FitResult {
    pub source: String,
    pub summary: ModelSummary,
    pub context_length: u32,
    pub kv: KvType,
    pub hardware: HwSnapshot,
    /// Ampel mit Gewichten, KV-Cache, Puffer und Grund.
    pub report: FitReport,
}

pub async fn fit(ctx: &Ctx, args: FitArgs) -> Result<FitResult, CmdError> {
    check_context(args.context_length)?;
    let (r, hw) = tokio::join!(
        target::resolve(ctx, &args.target, args.quant.as_deref(), args.file.as_deref()),
        target::hw_snapshot()
    );
    let (r, hardware) = (r?, hw?);
    let summary = r.header().summary();
    let report = target::estimate(&summary, r.weights(), args.context_length, args.kv, &hardware);
    Ok(FitResult { source: r.source(), summary, context_length: args.context_length, kv: args.kv, hardware, report })
}

fn target_props() -> Value {
    json!({
        "target": schema::string("GGUF-Datei, lokales Modell (backend/id, siehe models.list) oder Hugging-Face-Repo (besitzer/name)"),
        "quant": schema::string("Nur bei einem Repo: Quantisierung, z. B. Q4_K_M (Vorgabe: Q4_K_M, sonst die nächstkleinere)"),
        "file": schema::string("Nur bei einem Repo: genaue Datei; schließt quant aus"),
    })
}

pub(crate) fn kv_schema() -> Value {
    schema::one_of("Datentyp des KV-Caches (Vorgabe f16; q8_0 halbiert, q4_0 viertelt ihn etwa)", &["f16", "q8_0", "q4_0"])
}

pub(crate) fn context_schema() -> Value {
    schema::integer(
        "Kontextlänge in Tokens (Vorgabe 8192)",
        *target::CONTEXT_RANGE.start() as u64,
        *target::CONTEXT_RANGE.end() as u64,
    )
}

command!(
    InfoCmd,
    "models.info",
    "Modell-Metadaten",
    "Liest die Metadaten einer GGUF-Datei: Architektur, Parameter, Quantisierung, Kontext, Schichten, Köpfe, KV-Cache pro Token, Chat-Vorlage, Lizenz und alle Schlüssel des Kopfes. Bei einem Hugging-Face-Repo nur den Kopf per HTTP-Range, ohne Download. Fehlende Angaben kommen als Fact mit Grund.",
    Effect::Network,
    schema::object(target_props(), &["target"]),
    info
);

command!(
    FitCmd,
    "models.fit",
    "Passt das Modell?",
    "Schätzt den Speicherbedarf (Gewichte + KV-Cache bei context_length und kv + Puffer) und vergleicht ihn mit freiem Grafik- und Arbeitsspeicher. Ampel: fits, tight, partial_cpu, too_large oder not_estimable, jeweils mit Grund.",
    Effect::Network,
    {
        let mut p = target_props();
        p["context_length"] = context_schema();
        p["kv"] = kv_schema();
        schema::object(p, &["target"])
    },
    fit
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{parse_args, ErrorKind};

    #[test]
    fn fit_args_have_defaults_and_reject_unknown_kv() {
        let a: FitArgs = parse_args(json!({"target": "a/b"})).unwrap();
        assert_eq!(a.context_length, llmc_engine::DEFAULT_CONTEXT);
        assert_eq!(a.kv, KvType::F16);
        let a: FitArgs = parse_args(json!({"target": "a/b", "kv": "q8_0"})).unwrap();
        assert_eq!(a.kv, KvType::Q8_0);
        assert!(parse_args::<FitArgs>(json!({"target": "a/b", "kv": "q3"})).is_err());
        assert!(parse_args::<InfoArgs>(json!({})).is_err());
    }

    #[tokio::test]
    async fn fit_rejects_bad_context_before_any_lookup() {
        let a = FitArgs { target: "a/b".into(), context_length: 10, ..Default::default() };
        assert_eq!(fit(&Ctx::with_defaults(), a).await.unwrap_err().kind, ErrorKind::InvalidArgs);
    }

    #[tokio::test]
    async fn info_rejects_quant_and_file_together() {
        let a = InfoArgs { target: "a/b".into(), quant: Some("Q4_K_M".into()), file: Some("x.gguf".into()) };
        assert_eq!(info(&Ctx::with_defaults(), a).await.unwrap_err().kind, ErrorKind::InvalidArgs);
    }
}
