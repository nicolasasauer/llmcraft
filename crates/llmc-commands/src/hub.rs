//! Befehle rund um Hugging Face: `hub.search` und `hub.files`.
//! Herunterladen ist `models.pull`, Metadaten und Hardware-Check sind
//! `models.info` und `models.fit`.

use crate::gguf::{context_schema, kv_schema};
use crate::target::{self, check_context, check_repo, hub_err, HwSnapshot};
use crate::{command, schema, CmdError, Ctx, Effect};
use llmc_core::Fact;
use llmc_gguf::{KvType, ModelSummary};
use llmc_hub::RepoHit;
use llmc_hw::FitReport;
use serde::{Deserialize, Serialize};
use serde_json::json;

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
        return Err(CmdError::invalid("query ist leer"));
    }
    if !(1..=100).contains(&args.limit) {
        return Err(CmdError::invalid("limit muss zwischen 1 und 100 liegen"));
    }
    ctx.hub.search(&args.query, args.limit).await.map_err(|e| CmdError::failed(e.to_string()))
}

command!(
    SearchCmd,
    "hub.search",
    "Hugging Face durchsuchen",
    "Sucht GGUF-Modelle auf Hugging Face (nach Downloads sortiert).",
    Effect::Network,
    schema::object(
        json!({
            "query": schema::string("Suchtext, z. B. qwen2.5 7b instruct"),
            "limit": schema::integer("Höchstzahl der Treffer (Vorgabe 15)", 1, 100),
        }),
        &["query"]
    ),
    search
);

fn default_context() -> u32 {
    llmc_engine::DEFAULT_CONTEXT
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilesArgs {
    /// Repo `besitzer/name`.
    pub repo: String,
    /// Kontextlänge für den Hardware-Check (Vorgabe 8192).
    #[serde(default = "default_context")]
    pub context_length: u32,
    #[serde(default)]
    pub kv: KvType,
}

impl Default for FilesArgs {
    fn default() -> Self {
        Self { repo: String::new(), context_length: default_context(), kv: KvType::default() }
    }
}

/// Eine wählbare Variante eines Repos.
#[derive(Debug, Clone, Serialize)]
pub struct FileRow {
    pub quant: Option<String>,
    /// Pfade im Repo; mehrere bei geteilten Dateien.
    pub files: Vec<String>,
    pub size_bytes: u64,
    /// Hilfsdatei (mmproj, imatrix, …) statt eigenständigem Modell; dann ohne Ampel.
    pub auxiliary: Option<String>,
    /// Ampel; `None` nur bei Hilfsdateien.
    pub fit: Option<FitReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FilesResult {
    pub repo: String,
    /// Aus dem Kopf der Vorgabe-Variante; unbekannt mit Grund, wenn nicht lesbar.
    pub summary: Fact<ModelSummary>,
    pub context_length: u32,
    pub kv: KvType,
    pub hardware: HwSnapshot,
    pub variants: Vec<FileRow>,
}

pub async fn files(ctx: &Ctx, args: FilesArgs) -> Result<FilesResult, CmdError> {
    check_repo(&args.repo)?;
    check_context(args.context_length)?;
    let (variants, hardware) = tokio::join!(ctx.hub.variants(&args.repo), target::hw_snapshot());
    let (variants, hardware) = (variants.map_err(hub_err)?, hardware?);
    if variants.is_empty() {
        return Err(CmdError::not_found(format!("{} enthält keine GGUF-Dateien", args.repo)));
    }
    // Der KV-Cache pro Token ist für alle Quantisierungen eines Modells gleich:
    // ein Kopf (der Vorgabe-Variante) reicht für die ganze Liste.
    let summary = match llmc_hub::pick_variant(&variants, None, None) {
        Ok(v) => match ctx.hub.remote_header(&args.repo, &v.files[0].path).await {
            Ok(h) => Fact::known(h.summary()),
            Err(e) => Fact::unknown(format!("GGUF-Kopf nicht lesbar: {e}")),
        },
        Err(e) => Fact::unknown(e),
    };
    let kv_per_token = match summary.get() {
        Some(s) => s.kv_bytes_per_token(args.kv),
        None => Fact::unknown(summary.note.clone().unwrap_or_default()),
    };
    let rows = variants
        .into_iter()
        .map(|v| {
            let size_bytes = v.total_size();
            FileRow {
                fit: v
                    .auxiliary
                    .is_none()
                    .then(|| target::estimate_with(kv_per_token.clone(), size_bytes, args.context_length, &hardware)),
                quant: v.quant,
                files: v.files.into_iter().map(|f| f.path).collect(),
                size_bytes,
                auxiliary: v.auxiliary,
            }
        })
        .collect();
    Ok(FilesResult { repo: args.repo, summary, context_length: args.context_length, kv: args.kv, hardware, variants: rows })
}

command!(
    FilesCmd,
    "hub.files",
    "Dateien eines Repos",
    "Listet die GGUF-Varianten eines Hugging-Face-Repos (Quantisierung, Größe, Teile, Hilfsdateien) mit Hardware-Ampel für context_length und kv. Liest dafür nur den Kopf einer Datei per HTTP-Range. Herunterladen mit models.pull.",
    Effect::Network,
    schema::object(
        json!({
            "repo": schema::string("Repo besitzer/name, z. B. bartowski/Qwen2.5-7B-Instruct-GGUF (siehe hub.search)"),
            "context_length": context_schema(),
            "kv": kv_schema(),
        }),
        &["repo"]
    ),
    files
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    #[tokio::test]
    async fn files_checks_repo_and_context_offline() {
        let ctx = Ctx::with_defaults();
        let bad = FilesArgs { repo: "kein-repo".into(), ..Default::default() };
        assert_eq!(files(&ctx, bad).await.unwrap_err().kind, ErrorKind::InvalidArgs);
        let bad = FilesArgs { repo: "a/b".into(), context_length: 1, ..Default::default() };
        assert_eq!(files(&ctx, bad).await.unwrap_err().kind, ErrorKind::InvalidArgs);
    }

    #[tokio::test]
    async fn search_checks_args() {
        let ctx = Ctx::with_defaults();
        let e = search(&ctx, SearchArgs { query: " ".into(), limit: 5 }).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::InvalidArgs);
        let e = search(&ctx, SearchArgs { query: "qwen".into(), limit: 0 }).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::InvalidArgs);
    }
}
