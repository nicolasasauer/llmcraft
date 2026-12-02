//! `search`, `files`, `pull`: Hugging Face als Modellquelle. Die Arbeit tun die
//! Befehle `hub.search`, `hub.files` und `models.pull` aus `llmc-commands`.

use crate::target::{verdict_colored, FitArgs};
use crate::ui;
use anyhow::Result;
use indicatif::{ProgressBar, ProgressStyle};
use llmc_commands::{Checksum, Ctx, FilesArgs, Progress, PullArgs, SearchArgs};
use llmc_core::human_bytes;
use tokio::sync::mpsc;

pub async fn search(query: &str, limit: u32, json: bool) -> Result<i32> {
    let hits = llmc_commands::search(&Ctx::with_defaults(), SearchArgs { query: query.to_string(), limit }).await?;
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

pub async fn files(repo: &str, fit: &FitArgs, json: bool) -> Result<i32> {
    let args = FilesArgs { repo: repo.to_string(), context_length: fit.ctx, kv: fit.kv };
    let r = llmc_commands::files(&Ctx::with_defaults(), args).await?;
    if json {
        ui::print_json(&r.variants)?;
        return Ok(0);
    }
    match r.summary.get() {
        Some(s) => println!(
            "{} {}",
            ui::bold(&s.name.show(|n| n.clone())),
            ui::dim(&format!("· {} · Kontext bis {}", s.architecture, s.context_length.show(|c| c.to_string())))
        ),
        None => println!("{}", ui::yellow(&r.summary.note.clone().unwrap_or_default())),
    }
    println!("{}", ui::dim(&format!("Hardware-Check für {} Tokens Kontext · {}", r.context_length, r.hardware.gpu_label)));
    println!();
    let table: Vec<Vec<String>> = r
        .variants
        .iter()
        .map(|v| {
            let name = v.files[0].rsplit('/').next().unwrap_or(&v.files[0]).to_string();
            vec![
                v.quant.clone().unwrap_or_else(|| "?".into()),
                human_bytes(v.size_bytes),
                if v.files.len() > 1 { format!("{} Teile", v.files.len()) } else { String::new() },
                match (&v.fit, &v.auxiliary) {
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

pub async fn pull(repo: &str, quant: Option<String>, file: Option<String>, force: bool, json: bool) -> Result<i32> {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let ctx = Ctx::with_defaults().with_progress(tx);
    let args = PullArgs { repo: repo.to_string(), quant, file, force };
    let pb = if json { ProgressBar::hidden() } else { ProgressBar::new(0) };
    pb.set_style(
        ProgressStyle::with_template("{msg:30!} {bar:30} {bytes}/{total_bytes} {bytes_per_sec} · noch {eta}")
            .unwrap()
            .progress_chars("█▓░"),
    );
    let bar = pb.clone();
    let show = async move {
        while let Some(p) = rx.recv().await {
            if let Progress::Bytes { done, total, note } = p {
                if let Some(t) = total.get() {
                    bar.set_length(*t);
                }
                if let Some(n) = note {
                    bar.set_message(n);
                }
                bar.set_position(done);
            }
        }
    };
    // Der Befehl hält den Sender bis zum Ende; danach endet auch die Anzeige.
    let (r, ()) = tokio::join!(async move { llmc_commands::pull(&ctx, args).await }, show);
    let r = r?;
    pb.finish();

    if json {
        ui::print_json(&r)?;
        return Ok(0);
    }
    println!();
    println!("{} {}", ui::green("Fertig:"), r.files[0].path.display());
    println!(
        "{}",
        ui::dim(&format!(
            "{} · {}",
            r.quant.as_deref().unwrap_or("?"),
            verdict_colored(r.fit.verdict)
        ))
    );
    if let Some(reason) = &r.fit.reason {
        println!("{}", ui::dim(reason));
    }
    for f in r.files.iter().filter(|f| f.checksum == Checksum::Unavailable) {
        println!("{}", ui::yellow(&format!("{}: keine Prüfsumme auf Hugging Face, nicht geprüft", f.path.display())));
    }
    println!("{}", ui::dim(&format!("Starten mit: llmcraft-cli run {}", r.model)));
    Ok(0)
}
