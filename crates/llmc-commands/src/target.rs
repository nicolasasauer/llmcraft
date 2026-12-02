//! Gemeinsame Grundlage von `models.info`, `models.fit`, `hub.files` und
//! `models.pull`: ein Modell finden (GGUF-Datei, lokales Modell oder
//! Hugging-Face-Repo), seinen GGUF-Kopf lesen, die Hardware erfassen und den
//! Speicherbedarf schätzen.

use crate::{CmdError, Ctx, ErrorKind};
use llmc_core::{human_bytes, Fact};
use llmc_gguf::{GgufHeader, KvType, ModelSummary};
use llmc_hub::{HubError, Variant};
use llmc_hw::{FitInput, FitReport};
use serde::Serialize;
use std::path::PathBuf;

/// Gültige Kontextlängen für Schätzungen, wie bei `chat.send`.
pub(crate) const CONTEXT_RANGE: std::ops::RangeInclusive<u32> = 256..=1_048_576;

const BACKENDS: [&str; 4] = ["llmcraft/", "llamacpp/", "ollama/", "lmstudio/"];

/// Ein gefundenes Modell samt gelesenem GGUF-Kopf.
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

    /// Größe aller Gewichtsdateien (bei geteilten Dateien alle Teile).
    pub fn weights(&self) -> u64 {
        match self {
            Resolved::Local { weights, .. } => *weights,
            Resolved::Remote { variant, .. } => variant.total_size(),
        }
    }

    /// Lesbare Herkunft: Pfad oder `repo/datei (Hugging Face)`.
    pub fn source(&self) -> String {
        match self {
            Resolved::Local { path, .. } => path.display().to_string(),
            Resolved::Remote { variant, .. } => format!("{}/{} (Hugging Face)", variant.repo, variant.display_name()),
        }
    }
}

/// Übersetzt Fehler von Hugging Face: fehlendes Repo oder fehlende Datei ist
/// `not_found`, ein ungültiger Repo-Name `invalid_args`, alles andere `failed`.
pub(crate) fn hub_err(e: HubError) -> CmdError {
    match &e {
        HubError::Status { status: 404, .. } => CmdError::not_found(e.to_string()),
        _ => CmdError::failed(e.to_string()),
    }
}

/// Prüft ein Repo `besitzer/name`.
pub(crate) fn check_repo(repo: &str) -> Result<(), CmdError> {
    llmc_hub::validate_repo(repo).map_err(|e| CmdError::invalid(e.to_string()))
}

/// `quant` und `file` schließen sich aus.
pub(crate) fn check_choice(quant: Option<&str>, file: Option<&str>) -> Result<(), CmdError> {
    if quant.is_some() && file.is_some() {
        return Err(CmdError::invalid("quant und file schließen sich aus"));
    }
    Ok(())
}

pub(crate) fn check_context(context_length: u32) -> Result<(), CmdError> {
    if !CONTEXT_RANGE.contains(&context_length) {
        return Err(CmdError::invalid(format!(
            "context_length muss zwischen {} und {} liegen",
            CONTEXT_RANGE.start(),
            CONTEXT_RANGE.end()
        )));
    }
    Ok(())
}

/// Wählt eine Variante; siehe [`llmc_hub::pick_variant`].
pub(crate) fn pick(variants: &[Variant], quant: Option<&str>, file: Option<&str>) -> Result<Variant, CmdError> {
    llmc_hub::pick_variant(variants, quant, file).map_err(CmdError::not_found)
}

/// Findet `target`: eine GGUF-Datei, ein lokales Modell (`backend/id` oder
/// eindeutiger Name) oder ein Hugging-Face-Repo (`besitzer/name`, dann mit
/// `quant` oder `file`). Den Kopf eines Repos liest es per HTTP-Range, ohne
/// Download. `quant` und `file` gelten nur für ein Repo; sonst werden sie
/// mit Grund abgelehnt statt still übergangen.
pub async fn resolve(ctx: &Ctx, target: &str, quant: Option<&str>, file: Option<&str>) -> Result<Resolved, CmdError> {
    if target.trim().is_empty() {
        return Err(CmdError::invalid("target ist leer"));
    }
    check_choice(quant, file)?;
    let only_repo = || {
        if quant.is_some() || file.is_some() {
            Err(CmdError::invalid("quant und file gelten nur für ein Hugging-Face-Repo"))
        } else {
            Ok(())
        }
    };
    let path = PathBuf::from(target);
    if path.is_file() {
        only_repo()?;
        return local(path).await;
    }
    let is_backend_name = BACKENDS.iter().any(|p| target.starts_with(p));
    if !is_backend_name && llmc_hub::validate_repo(target).is_ok() {
        let variants = ctx.hub.variants(target).await.map_err(hub_err)?;
        let variant = pick(&variants, quant, file)?;
        let header = ctx
            .hub
            .remote_header(&variant.repo, &variant.files[0].path)
            .await
            .map_err(|e| CmdError::failed(format!("Kopf von {} nicht lesbar: {e}", variant.display_name())))?;
        return Ok(Resolved::Remote { variant, header });
    }
    only_repo()?;
    let entry = ctx.engine.resolve(target).await.map_err(CmdError::not_found)?;
    match entry.path {
        Some(p) => local(p).await,
        None => Err(CmdError::new(
            ErrorKind::Unsupported,
            format!(
                "{} wird von {} verwaltet; dessen Datei kann LLM Craft nicht lesen. \
                 Mit einer GGUF-Datei oder einem Hugging-Face-Repo geht es.",
                entry.full_name(),
                entry.backend
            ),
        )),
    }
}

async fn local(path: PathBuf) -> Result<Resolved, CmdError> {
    tokio::task::spawn_blocking(move || {
        let header = llmc_gguf::read_header_from_file(&path)
            .map_err(|e| CmdError::failed(format!("{} nicht lesbar: {e}", path.display())))?
            .map_err(|e| CmdError::invalid(format!("{} ist keine lesbare GGUF-Datei: {e}", path.display())))?;
        let weights = llmc_engine::gguf_total_size(&path);
        Ok(Resolved::Local { path, header, weights })
    })
    .await
    .map_err(|e| CmdError::failed(format!("Lesen abgebrochen: {e}")))?
}

/// Was die Speicherschätzung über die Hardware wissen muss.
#[derive(Debug, Clone, Serialize)]
pub struct HwSnapshot {
    /// Lesbare Zeile, z. B. `RTX 4070: 9,1 GiB frei von 12 GiB`.
    pub gpu_label: String,
    pub vram_free_bytes: Fact<u64>,
    pub ram_available_bytes: Fact<u64>,
}

/// Erfasst GPU und Arbeitsspeicher (blockierende Abfragen laufen abseits).
pub async fn hw_snapshot() -> Result<HwSnapshot, CmdError> {
    tokio::task::spawn_blocking(|| {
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
                vram_free_bytes: g.vram_free_bytes(),
                ram_available_bytes: mem.available_bytes,
            },
            None => HwSnapshot {
                gpu_label: format!("keine GPU erkannt ({})", report.note.clone().unwrap_or_default()),
                vram_free_bytes: Fact::unknown(format!("keine GPU erkannt: {}", report.note.unwrap_or_default())),
                ram_available_bytes: mem.available_bytes,
            },
        }
    })
    .await
    .map_err(|e| CmdError::failed(format!("Hardware-Erkennung: {e}")))
}

/// Schätzt den Speicherbedarf. `kv_bytes_per_token` darf unbekannt sein;
/// dann lautet die Ampel „nicht abschätzbar“ mit Grund.
pub fn estimate_with(kv_bytes_per_token: Fact<f64>, weights: u64, context_length: u32, hw: &HwSnapshot) -> FitReport {
    llmc_hw::estimate(&FitInput {
        weights_bytes: weights,
        kv_bytes_per_token,
        context_length: context_length as u64,
        vram_free_bytes: hw.vram_free_bytes.clone(),
        ram_available_bytes: hw.ram_available_bytes.clone(),
    })
}

/// Schätzt den Speicherbedarf eines Modells mit bekanntem GGUF-Kopf.
pub fn estimate(summary: &ModelSummary, weights: u64, context_length: u32, kv: KvType, hw: &HwSnapshot) -> FitReport {
    estimate_with(summary.kv_bytes_per_token(kv), weights, context_length, hw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quant_and_file_exclude_each_other() {
        assert!(check_choice(Some("Q4_K_M"), Some("a.gguf")).is_err());
        assert!(check_choice(Some("Q4_K_M"), None).is_ok());
    }

    #[test]
    fn context_is_range_checked() {
        assert!(check_context(100).is_err());
        assert!(check_context(8192).is_ok());
        assert!(check_context(2_000_000).is_err());
    }

    #[tokio::test]
    async fn quant_is_rejected_for_local_models() {
        let ctx = Ctx::with_defaults();
        let e = resolve(&ctx, "llmcraft/gibt-es-nicht", Some("Q4_K_M"), None).await.err().unwrap();
        assert_eq!(e.kind, ErrorKind::InvalidArgs);
        let e = resolve(&ctx, "  ", None, None).await.err().unwrap();
        assert_eq!(e.kind, ErrorKind::InvalidArgs);
    }

    #[test]
    fn unknown_kv_cache_is_not_estimable() {
        let hw = HwSnapshot {
            gpu_label: "Test".into(),
            vram_free_bytes: Fact::known(8 << 30),
            ram_available_bytes: Fact::known(16 << 30),
        };
        let r = estimate_with(Fact::unknown("Kopf fehlt"), 1 << 30, 8192, &hw);
        assert_eq!(r.verdict, llmc_hw::Verdict::NotEstimable);
        assert!(r.reason.unwrap().contains("Kopf fehlt"));
    }
}
