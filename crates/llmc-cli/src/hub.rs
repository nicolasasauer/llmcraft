//! `search`, `files`, `pull`: Hugging Face als Modellquelle.

use crate::target::{gpu_label, verdict_colored};
use crate::ui;
use anyhow::Result;
use indicatif::{ProgressBar, ProgressStyle};
use llmc_commands::{Ctx, FilesArgs, Progress, PullArgs, SearchArgs};
use llmc_core::human_bytes;
use llmc_l10n::{fp, t};

pub async fn search(ctx: &Ctx, query: String, limit: u32, json: bool) -> Result<i32> {
    let hits = llmc_commands::search(ctx, SearchArgs { query: query.clone(), limit }).await?;
    if json {
        ui::print_json(&hits)?;
        return Ok(0);
    }
    if hits.is_empty() {
        println!("{}", fp("No GGUF repos found for {query}.", &[("query", &format!("{query:?}"))]));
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
                if gated { ui::yellow(t("gated")) } else { String::new() },
            ]
        })
        .collect();
    ui::table(&[t("Repo"), t("Downloads"), t("Likes"), t("Changed"), ""], &rows);
    println!();
    println!("{}", ui::dim(t("Next: llmcraft-cli files <repo>")));
    Ok(0)
}

pub async fn files(ctx: &Ctx, repo: String, context_length: u32, kv: String, json: bool) -> Result<i32> {
    let r = llmc_commands::files(ctx, FilesArgs { repo, context_length: Some(context_length), kv: Some(kv) }).await?;
    if json {
        ui::print_json(&r)?;
        return Ok(0);
    }
    if let Some(s) = &r.summary {
        let detail = fp(
            "· {architecture} · context up to {context}",
            &[("architecture", &s.architecture.to_string()), ("context", &s.context_length.show(|c| c.to_string()))],
        );
        println!("{} {}", ui::bold(&s.name.show(|n| n.clone())), ui::dim(&detail));
    }
    let check = fp("Hardware check for {n} tokens of context · {gpu}", &[("n", &r.context_length.to_string()), ("gpu", &gpu_label(&r.hardware))]);
    println!("{}", ui::dim(&check));
    if r.compute == llmc_commands::Compute::Cpu && r.hardware.gpu.is_some() {
        println!(
            "{}",
            ui::dim(t(
                "The check is for the CPU: the built-in engine does not use the graphics card. With llama-server installed, it checks against graphics memory."
            ))
        );
    }
    if let Some(e) = &r.summary_error {
        println!("{}", ui::yellow(&fp("The GGUF header cannot be read, so there is no hardware check: {reason}", &[("reason", e)])));
    }
    println!();
    let table: Vec<Vec<String>> = r
        .variants
        .iter()
        .map(|row| {
            let first = row.files.first().map(String::as_str).unwrap_or_default();
            let name = first.rsplit('/').next().unwrap_or(first).to_string();
            vec![
                row.quant.clone().unwrap_or_else(|| "?".into()),
                human_bytes(row.size_bytes),
                if row.files.len() > 1 { fp("{n} parts", &[("n", &row.files.len().to_string())]) } else { String::new() },
                match (&row.fit, &row.auxiliary) {
                    (_, Some(kind)) => ui::dim(kind),
                    (Some(f), None) => verdict_colored(f.verdict),
                    (None, None) => ui::dim("—"),
                },
                name,
            ]
        })
        .collect();
    ui::table(&[t("Quant"), t("Size"), "", t("Fits?"), t("File")], &table);
    println!();
    println!("{}", ui::dim(&fp("Download: llmcraft-cli pull {repo} --quant <Quant>", &[("repo", &r.repo)])));
    Ok(0)
}

pub async fn pull(ctx: &Ctx, args: PullArgs, json: bool) -> Result<i32> {
    let plan = llmc_commands::pull_plan(ctx, &args).await?;
    if !json {
        println!(
            "{} {} · {} · {}",
            ui::bold(&plan.summary.name.show(|n| n.clone())),
            ui::dim(&format!("({})", plan.variant.quant.clone().unwrap_or_else(|| "?".into()))),
            human_bytes(plan.variant.total_size()),
            verdict_colored(plan.fit.verdict)
        );
        if let Some(r) = &plan.fit.reason {
            println!("{}", ui::dim(r));
        }
    }

    let pb = if json { ProgressBar::hidden() } else { ProgressBar::new(plan.variant.total_size()) };
    if let Ok(style) = ProgressStyle::with_template("{msg:30!} {bar:30} {bytes}/{total_bytes} {bytes_per_sec} · {eta}") {
        pb.set_style(style.progress_chars("█▓░"));
    }
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let ctx = ctx.clone().with_progress(tx);
    let bar = pb.clone();
    let show = tokio::spawn(async move {
        while let Some(p) = rx.recv().await {
            if let Progress::Bytes { done, note, .. } = p {
                bar.set_position(done);
                if let Some(n) = note {
                    bar.set_message(n);
                }
            }
        }
    });
    let result = llmc_commands::pull_planned(&ctx, plan, args.force).await;
    drop(ctx);
    let _ = show.await;
    pb.finish();
    let result = result?;

    if json {
        ui::print_json(&result)?;
    } else {
        println!();
        if let Some(first) = result.files.first() {
            println!("{} {}", ui::green(t("Done:")), first.display());
        }
        println!("{}", ui::dim(&fp("Start with: llmcraft-cli run {model}", &[("model", &result.model)])));
    }
    Ok(0)
}
