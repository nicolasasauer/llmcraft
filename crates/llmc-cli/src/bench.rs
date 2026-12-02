//! `bench`: Performance-Bench eines Modells über mehrere Kontextlängen.
//!
//! Die Messung selbst steckt im Befehl `bench.run` (`llmc-commands`), damit
//! CLI, App und Agenten (MCP) dasselbe messen. Hier stehen nur Argumente,
//! Fortschritt (stderr) und Ausgabe (Tabelle oder JSON auf stdout).

use crate::ui;
use anyhow::{anyhow, Result};
use clap::Args;
use llmc_commands::{BenchArgs, BenchReport, Ctx, ErrorKind, Progress, Stat};
use llmc_core::{Fact, GpuMode};
use tokio::sync::mpsc;

#[derive(Args, Debug)]
pub struct BenchCliArgs {
    /// Modell: backend/id oder eindeutiger Name (`llmcraft-cli models`)
    pub model: String,
    /// Kontextlängen in Tokens, mit Komma getrennt, z. B. 2048,8192
    #[arg(long, value_delimiter = ',', required = true, num_args = 1..)]
    pub ctx: Vec<u32>,
    /// Zu erzeugende Tokens je Lauf
    #[arg(long, default_value_t = 128)]
    pub gen: u32,
    /// Wiederholungen je Kontextlänge
    #[arg(long, default_value_t = 3)]
    pub reps: u32,
    /// GPU-Anteil: auto, max, off
    #[arg(long, default_value = "auto", value_parser = crate::run::parse_gpu)]
    pub gpu: GpuMode,
}

impl BenchCliArgs {
    fn to_args(&self) -> BenchArgs {
        BenchArgs { model: self.model.clone(), contexts: self.ctx.clone(), gen: self.gen, reps: self.reps, gpu: self.gpu }
    }
}

pub async fn run(args: BenchCliArgs, json: bool) -> Result<i32> {
    let bargs = args.to_args();
    // Unsinnige Werte sofort ablehnen, ohne erst Backends abzufragen.
    llmc_commands::bench::check_args(&bargs).map_err(|e| anyhow!(e))?;

    let (tx, mut rx) = mpsc::unbounded_channel::<Progress>();
    let ctx = Ctx::with_defaults().with_progress(tx);
    let cancel = ctx.cancel.clone();
    let printer = tokio::spawn(async move {
        while let Some(p) = rx.recv().await {
            if let Progress::Bench { context, run, runs, step, steps, note } = p {
                if json {
                    continue;
                }
                let what = if run == 0 { "Aufwärmen".to_string() } else { format!("Lauf {run}/{runs}") };
                eprintln!("{}", ui::dim(&format!("[{step}/{steps}] Kontext {context} · {what} · {note}")));
            }
        }
    });

    let result = tokio::select! {
        r = llmc_commands::bench(&ctx, bargs) => r,
        _ = tokio::signal::ctrl_c() => {
            cancel.cancel();
            Err(llmc_commands::CmdError::cancelled())
        }
    };
    ctx.engine.shutdown().await;
    drop(ctx);
    let _ = printer.await;

    let report = match result {
        Ok(r) => r,
        Err(e) if e.kind == ErrorKind::Cancelled => {
            eprintln!("{}", ui::yellow("abgebrochen"));
            return Ok(130);
        }
        Err(e) => return Err(anyhow!(e)),
    };
    if json {
        ui::print_json(&report)?;
    } else {
        print_table(&report);
    }
    Ok(0)
}

/// `Median ±Streuung`, bei einem Lauf nur der Wert.
fn show_stat(f: &Fact<Stat>, digits: usize) -> String {
    f.show(|s| match s.spread_percent() {
        Some(p) => format!("{:.digits$} ±{p:.0}%", s.median),
        None => format!("{:.digits$}", s.median),
    })
}

fn print_table(r: &BenchReport) {
    ui::section(&format!("Bench {} · {} Tokens je Lauf · {} Wiederholungen", r.model, r.gen, r.reps));
    let rows: Vec<Vec<String>> = r
        .points
        .iter()
        .map(|p| {
            vec![
                p.context.to_string(),
                show_stat(&p.prompt_tokens, 0),
                show_stat(&p.prompt_tokens_per_second, 1),
                show_stat(&p.time_to_first_token_ms, 0),
                show_stat(&p.completion_tokens, 0),
                show_stat(&p.tokens_per_second, 1),
            ]
        })
        .collect();
    ui::table(&["Kontext", "Prompt", "Prompt t/s", "TTFT ms", "Erzeugt", "Gen. t/s"], &rows);
    println!("{}", ui::dim("Median über die Läufe, ± relative Standardabweichung"));

    // Gründe für fehlende Werte und Hinweise zu einzelnen Spalten.
    for p in &r.points {
        let cols: [(&str, &Fact<Stat>); 5] = [
            ("Prompt", &p.prompt_tokens),
            ("Prompt t/s", &p.prompt_tokens_per_second),
            ("TTFT", &p.time_to_first_token_ms),
            ("Erzeugt", &p.completion_tokens),
            ("Gen. t/s", &p.tokens_per_second),
        ];
        for (name, f) in cols {
            if let Some(note) = &f.note {
                let line = format!("Kontext {} · {name}: {note}", p.context);
                if f.is_known() {
                    println!("{}", ui::dim(&line));
                } else {
                    println!("{}", ui::yellow(&line));
                }
            }
        }
        // Hinweise einzelner Läufe (z. B. Tokens aus dem Cache), je Art einmal.
        let mut seen: Vec<String> = Vec::new();
        for run in &p.runs {
            for (name, f) in [("Prompt t/s", &run.prompt_tokens_per_second), ("TTFT", &run.time_to_first_token_ms)] {
                if let (true, Some(n)) = (f.is_known(), &f.note) {
                    let line = format!("Kontext {} · {name}: {n}", p.context);
                    if !seen.contains(&line) {
                        println!("{}", ui::dim(&line));
                        seen.push(line);
                    }
                }
            }
        }
    }
    for n in &r.notes {
        println!("{}", ui::dim(&format!("· {n}")));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct T {
        #[command(flatten)]
        a: BenchCliArgs,
    }

    #[test]
    fn parses_context_list_and_defaults() {
        let t = T::try_parse_from(["x", "m", "--ctx", "2048,8192"]).unwrap();
        assert_eq!(t.a.ctx, vec![2048, 8192]);
        assert_eq!((t.a.gen, t.a.reps), (128, 3));
        let t = T::try_parse_from(["x", "m", "--ctx", "4096", "--gen", "64", "--reps", "5"]).unwrap();
        assert_eq!((t.a.ctx.as_slice(), t.a.gen, t.a.reps), (&[4096][..], 64, 5));
    }

    #[test]
    fn rejects_missing_or_malformed_context() {
        assert!(T::try_parse_from(["x", "m"]).is_err());
        assert!(T::try_parse_from(["x", "m", "--ctx", "2k"]).is_err());
        assert!(T::try_parse_from(["x", "m", "--ctx", "-1"]).is_err());
        // Formal gültig, aber unsinnig: lehnt die Prüfung mit Grund ab.
        let t = T::try_parse_from(["x", "m", "--ctx", "0"]).unwrap();
        assert!(llmc_commands::bench::check_args(&t.a.to_args()).is_err());
    }

    #[test]
    fn stat_shows_median_and_spread() {
        let f = Fact::known(Stat::of(&[10.0, 11.0, 12.0]).unwrap());
        assert_eq!(show_stat(&f, 1), "11.0 ±9%");
        let one = Fact::known(Stat::of(&[10.0]).unwrap());
        assert_eq!(show_stat(&one, 0), "10");
        assert_eq!(show_stat(&Fact::unknown("x"), 1), "—");
    }
}
