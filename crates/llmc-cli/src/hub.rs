//! `search`, `files`, `pull`: Hugging Face als Modellquelle.

use crate::target::{estimate, hw_snapshot, pick_variant, verdict_colored, FitArgs};
use crate::ui;
use anyhow::{bail, Context, Result};
use indicatif::{ProgressBar, ProgressStyle};
use llmc_core::{human_bytes, paths};
use llmc_hub::Hub;
use llmc_hw::{FitReport, Verdict};
use serde::Serialize;
use std::path::PathBuf;

pub async fn search(query: &str, limit: u32, json: bool) -> Result<i32> {
    let hits = Hub::new().search(query, limit).await?;
    if json {
        ui::print_json(&hits)?;
        return Ok(0);
    }
    if hits.is_empty() {
        println!("Keine GGUF-Repos zu {query:?} gefunden.");
        return Ok(0);
    }
    let rows: Vec<Vec<String>> = hits
        .iter()
        .map(|h| {
            let gated = !matches!(h.gated, serde_json::Value::Bool(false) | serde_json::Value::Null);
            vec![
                h.id.clone(),
                h.downloads.to_string(),
                h.likes.to_string(),
                h.last_modified.as_deref().map(|d| d.chars().take(10).collect()).unwrap_or_default(),
                if gated { ui::yellow("geschützt") } else { String::new() },
            ]
        })
        .collect();
    ui::table(&["Repo", "Downloads", "Likes", "Geändert", ""], &rows);
    println!();
    println!("{}", ui::dim("Weiter mit: llmcraft-cli files <repo>"));
    Ok(0)
}

#[derive(Serialize)]
struct FileRow {
    quant: Option<String>,
    files: Vec<String>,
    size_bytes: u64,
    auxiliary: Option<String>,
    fit: Option<FitReport>,
}

pub async fn files(repo: &str, fit: &FitArgs, json: bool) -> Result<i32> {
    let hub = Hub::new();
    let variants = hub.variants(repo).await?;
    if variants.is_empty() {
        bail!("{repo} enthält keine GGUF-Dateien");
    }
    // Der KV-Cache pro Token ist für alle Quantisierungen eines Modells gleich:
    // ein Kopf (der Vorgabe-Variante) reicht für die ganze Liste.
    let summary = match pick_variant(&variants, None, None) {
        Ok(v) => Some(hub.remote_header(repo, &v.files[0].path).await.map(|h| h.summary())),
        Err(_) => None,
    };
    let hw = hw_snapshot();
    let header_note = match &summary {
        Some(Err(e)) => Some(format!("GGUF-Kopf nicht lesbar: {e}")),
        _ => None,
    };
    let rows: Vec<FileRow> = variants
        .iter()
        .map(|v| FileRow {
            quant: v.quant.clone(),
            files: v.files.iter().map(|f| f.path.clone()).collect(),
            size_bytes: v.total_size(),
            auxiliary: v.auxiliary.clone(),
            fit: match (&summary, &v.auxiliary) {
                (Some(Ok(s)), None) => Some(estimate(s, v.total_size(), fit, &hw)),
                _ => None,
            },
        })
        .collect();

    if json {
        ui::print_json(&rows)?;
        return Ok(0);
    }
    if let Some(Ok(s)) = &summary {
        println!(
            "{} {}",
            ui::bold(&s.name.show(|n| n.clone())),
            ui::dim(&format!("· {} · Kontext bis {}", s.architecture, s.context_length.show(|c| c.to_string())))
        );
    }
    println!("{}", ui::dim(&format!("Hardware-Check für {} Tokens Kontext · {}", fit.ctx, hw.gpu_label)));
    if let Some(n) = header_note {
        println!("{}", ui::yellow(&n));
    }
    println!();
    let table: Vec<Vec<String>> = rows
        .iter()
        .map(|r| {
            let name = r.files[0].rsplit('/').next().unwrap_or(&r.files[0]).to_string();
            vec![
                r.quant.clone().unwrap_or_else(|| "?".into()),
                human_bytes(r.size_bytes),
                if r.files.len() > 1 { format!("{} Teile", r.files.len()) } else { String::new() },
                match (&r.fit, &r.auxiliary) {
                    (_, Some(kind)) => ui::dim(kind),
                    (Some(f), None) => verdict_colored(f.verdict),
                    (None, None) => ui::dim("—"),
                },
                name,
            ]
        })
        .collect();
    ui::table(&["Quant", "Größe", "", "Passt?", "Datei"], &table);
    println!();
    println!("{}", ui::dim(&format!("Herunterladen: llmcraft-cli pull {repo} --quant <Quant>")));
    Ok(0)
}

/// Nur der Dateiname, ohne Verzeichnisse und ohne Tricks wie `..`.
fn safe_file_name(path: &str) -> Result<String> {
    let name = path.rsplit('/').next().unwrap_or(path);
    if name.is_empty() || name.starts_with('.') || name.contains('\\') || name.contains(':') {
        bail!("unsicherer Dateiname im Repo: {path:?}");
    }
    Ok(name.to_string())
}

#[derive(Serialize)]
struct PullJson {
    model: String,
    files: Vec<PathBuf>,
    fit: FitReport,
}

pub async fn pull(repo: &str, quant: Option<String>, file: Option<String>, force: bool, json: bool) -> Result<i32> {
    let hub = Hub::new();
    let variants = hub.variants(repo).await?;
    let variant = pick_variant(&variants, quant.as_deref(), file.as_deref())?;
    let header = hub.remote_header(repo, &variant.files[0].path).await.context("GGUF-Kopf nicht lesbar")?;
    let summary = header.summary();
    let hw = hw_snapshot();
    let fit_args = FitArgs { ctx: llmc_engine::DEFAULT_CONTEXT, kv: Default::default() };
    let report = estimate(&summary, variant.total_size(), &fit_args, &hw);

    if !json {
        println!(
            "{} {} · {} · {}",
            ui::bold(&summary.name.show(|n| n.clone())),
            ui::dim(&format!("({})", variant.quant.clone().unwrap_or_else(|| "?".into()))),
            human_bytes(variant.total_size()),
            verdict_colored(report.verdict)
        );
        if let Some(r) = &report.reason {
            println!("{}", ui::dim(r));
        }
    }
    if report.verdict == Verdict::TooLarge && !force {
        bail!("das Modell passt weder in Grafik- noch Arbeitsspeicher; mit --force trotzdem laden");
    }

    let dir = paths::models_dir().join("huggingface").join(repo.replace('/', std::path::MAIN_SEPARATOR_STR));
    let mut done = Vec::new();
    for f in &variant.files {
        let dest = dir.join(safe_file_name(&f.path)?);
        let pb = if json { ProgressBar::hidden() } else { ProgressBar::new(f.size) };
        pb.set_style(
            ProgressStyle::with_template("{msg:30!} {bar:30} {bytes}/{total_bytes} {bytes_per_sec} · noch {eta}")
                .unwrap()
                .progress_chars("█▓░"),
        );
        pb.set_message(dest.file_name().unwrap().to_string_lossy().into_owned());
        let path = hub
            .download(repo, f, &dest, |have, _| pb.set_position(have))
            .await
            .with_context(|| format!("Download von {} fehlgeschlagen", f.path))?;
        pb.finish();
        done.push(path);
    }

    let stem = done[0].file_stem().unwrap().to_string_lossy().into_owned();
    let id = match stem.rsplit_once("-00001-of-") {
        Some((base, _)) => base.to_string(),
        None => stem,
    };
    let model = format!("llamacpp/{id}");
    if json {
        ui::print_json(&PullJson { model, files: done, fit: report })?;
    } else {
        println!();
        println!("{} {}", ui::green("Fertig:"), done[0].display());
        println!("{}", ui::dim(&format!("Starten mit: llmcraft-cli run {model}")));
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::safe_file_name;

    #[test]
    fn file_names_are_sanitized() {
        assert_eq!(safe_file_name("Q8_0/model-Q8_0.gguf").unwrap(), "model-Q8_0.gguf");
        assert!(safe_file_name("../..").is_err());
        assert!(safe_file_name("x/.hidden.gguf").is_err());
        assert!(safe_file_name("C:evil.gguf").is_err());
    }
}
