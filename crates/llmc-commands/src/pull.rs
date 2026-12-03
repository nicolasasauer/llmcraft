//! `models.pull`: ein Modell von Hugging Face herunterladen.
//!
//! Fortsetzbar (`.part`-Datei), mit SHA-256-Prüfung gegen die LFS-Metadaten.
//! Fortschritt geht als [`Progress::Bytes`] über alle Teile an
//! [`Ctx::progress`]. Abbruch über [`Ctx::cancel`] (oder Fallenlassen der
//! Future) lässt die `.part`-Datei liegen; der nächste Aufruf setzt dort fort.

use crate::target::{self, check_choice, check_repo, hub_err};
use crate::{command, schema, CmdError, Ctx, Effect, Progress};
use llmc_core::{human_bytes, Fact};
use llmc_gguf::KvType;
use llmc_hw::{FitReport, Verdict};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::PathBuf;

/// Fortschritt höchstens alle so vielen Bytes melden (und am Ende jeder Datei).
const REPORT_STEP: u64 = 4 << 20;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PullArgs {
    /// Repo `besitzer/name`.
    pub repo: String,
    /// Quantisierung (Vorgabe Q4_K_M, sonst die nächstkleinere).
    #[serde(default)]
    pub quant: Option<String>,
    /// Genaue Datei im Repo.
    #[serde(default)]
    pub file: Option<String>,
    /// Auch herunterladen, wenn der Hardware-Check „zu groß“ ergibt.
    #[serde(default)]
    pub force: bool,
}

/// Wie die Prüfsumme einer Datei geprüft wurde.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Checksum {
    /// SHA-256 nach dem Herunterladen geprüft und gleich.
    Verified,
    /// Die Datei lag schon vollständig vor (beim ersten Laden geprüft); nicht erneut gerechnet.
    AlreadyPresent,
    /// Hugging Face nennt für diese Datei keine Prüfsumme.
    Unavailable,
}

#[derive(Debug, Clone, Serialize)]
pub struct PulledFile {
    pub path: PathBuf,
    pub size_bytes: u64,
    pub sha256: Option<String>,
    pub checksum: Checksum,
}

#[derive(Debug, Clone, Serialize)]
pub struct PullResult {
    /// Name zum Starten, z. B. `llmcraft/Qwen2.5-7B-Instruct-Q4_K_M`.
    pub model: String,
    pub quant: Option<String>,
    pub files: Vec<PulledFile>,
    /// Hardware-Check bei Vorgabe-Kontext und f16-Cache.
    pub fit: FitReport,
}

fn check(args: &PullArgs) -> Result<(), CmdError> {
    check_repo(&args.repo)?;
    check_choice(args.quant.as_deref(), args.file.as_deref())
}

pub async fn pull(ctx: &Ctx, args: PullArgs) -> Result<PullResult, CmdError> {
    check(&args)?;
    let variants = ctx.hub.variants(&args.repo).await.map_err(hub_err)?;
    let variant = target::pick(&variants, args.quant.as_deref(), args.file.as_deref())?;
    let (header, hw) = tokio::join!(ctx.hub.remote_header(&args.repo, &variant.files[0].path), target::hw_snapshot());
    let header = header.map_err(|e| CmdError::failed(format!("GGUF-Kopf nicht lesbar: {e}")))?;
    let summary = header.summary();
    let fit = target::estimate(&summary, variant.total_size(), llmc_engine::DEFAULT_CONTEXT, KvType::F16, &hw?);
    if fit.verdict == Verdict::TooLarge && !args.force {
        return Err(CmdError::failed(format!(
            "{} ({}, {}) passt weder in Grafik- noch Arbeitsspeicher; mit force trotzdem herunterladen",
            summary.name.show(|n| n.clone()),
            variant.quant.as_deref().unwrap_or("?"),
            human_bytes(variant.total_size())
        )));
    }

    let total = variant.total_size();
    let mut before = 0u64;
    let mut done = Vec::with_capacity(variant.files.len());
    for f in &variant.files {
        let dest = llmc_hub::local_path(&args.repo, &f.path).map_err(CmdError::invalid)?;
        let present = tokio::fs::metadata(&dest).await.is_ok_and(|m| m.len() == f.size);
        let name = dest.file_name().map(|n| n.to_string_lossy().into_owned());
        let mut last = None::<u64>;
        let download = ctx.hub.download(&args.repo, f, &dest, |have, size| {
            if last.is_none_or(|l| have >= l + REPORT_STEP || have == size) {
                last = Some(have);
                ctx.report(Progress::Bytes { done: before + have, total: Fact::known(total), note: name.clone() });
            }
        });
        let path = tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => return Err(CmdError::cancelled()),
            r = download => r.map_err(|e| CmdError::failed(format!("Download von {} fehlgeschlagen: {e}", f.path)))?,
        };
        before += f.size;
        let checksum = match (&f.sha256, present) {
            (_, true) => Checksum::AlreadyPresent,
            (Some(_), false) => Checksum::Verified,
            (None, false) => Checksum::Unavailable,
        };
        done.push(PulledFile { path, size_bytes: f.size, sha256: f.sha256.clone(), checksum });
    }
    let model = format!("{}/{}", llmc_engine::NATIVE, llmc_hub::model_id(&done[0].path));
    Ok(PullResult { model, quant: variant.quant, files: done, fit })
}

command!(
    PullCmd,
    "models.pull",
    "Modell herunterladen",
    "Lädt eine GGUF-Variante eines Hugging-Face-Repos in den Modellordner (alle Teile, fortsetzbar, mit SHA-256-Prüfung). Vorher Hardware-Check bei 8192 Tokens Kontext; ist das Modell zu groß, nur mit force. Gibt den Modellnamen für chat.send zurück. Kann je nach Größe lange dauern.",
    Effect::Files,
    schema::object(
        json!({
            "repo": schema::string("Repo besitzer/name (siehe hub.search und hub.files)"),
            "quant": schema::string("Quantisierung, z. B. Q4_K_M (Vorgabe: Q4_K_M, sonst die nächstkleinere)"),
            "file": schema::string("Genaue Datei im Repo; schließt quant aus"),
            "force": schema::boolean("Auch herunterladen, wenn der Hardware-Check abrät"),
        }),
        &["repo"]
    ),
    pull
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{parse_args, ErrorKind};

    #[test]
    fn args_are_checked_before_any_download() {
        let a = PullArgs { repo: "../x".into(), ..Default::default() };
        assert_eq!(check(&a).unwrap_err().kind, ErrorKind::InvalidArgs);
        let a = PullArgs { repo: "a/b".into(), quant: Some("Q4_K_M".into()), file: Some("a.gguf".into()), force: false };
        assert_eq!(check(&a).unwrap_err().kind, ErrorKind::InvalidArgs);
        assert!(check(&PullArgs { repo: "a/b".into(), ..Default::default() }).is_ok());
        assert!(parse_args::<PullArgs>(json!({"repo": "a/b", "ctx": 1})).is_err());
    }

    #[tokio::test]
    async fn cancelled_pull_downloads_nothing() {
        let ctx = Ctx::with_defaults();
        ctx.cancel.cancel();
        let r = crate::Registry::with_defaults().run("models.pull", json!({"repo": "a/b"}), &ctx).await;
        assert_eq!(r.unwrap_err().kind, ErrorKind::Cancelled);
    }
}
