//! `monitor`: Auslastung von CPU, RAM und GPU laufend anzeigen, mit den
//! Prozessen, die am meisten brauchen. Auf Wunsch wird jede Messung als eine
//! JSON-Zeile aufgezeichnet.

use crate::ui;
use anyhow::Context;
use llmc_core::{human_bytes, Fact};
use llmc_hw::{ProcessRole, Sample, Sampler};
use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(clap::Args)]
pub struct MonitorArgs {
    /// Abstand der Messungen in Sekunden
    #[arg(long, default_value_t = 1.0)]
    interval: f64,
    /// Nach so vielen Messungen aufhören (Vorgabe: bis Strg+C)
    #[arg(long)]
    count: Option<u64>,
    /// So viele Prozesse ohne Inferenz-Rolle anzeigen
    #[arg(long, default_value_t = 10)]
    top: usize,
    /// Jede Messung als JSON-Zeile an diese Datei anhängen
    #[arg(long, value_name = "DATEI")]
    record: Option<PathBuf>,
}

pub fn run(args: MonitorArgs, json: bool) -> anyhow::Result<i32> {
    if !(0.2..=3600.0).contains(&args.interval) {
        anyhow::bail!("--interval muss zwischen 0,2 und 3600 Sekunden liegen");
    }
    let interval = Duration::from_secs_f64(args.interval);
    let mut record = match &args.record {
        Some(path) => {
            let f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .with_context(|| format!("Aufzeichnung {} öffnen", path.display()))?;
            eprintln!("{} {}", ui::dim("Zeichnet auf in"), path.display());
            Some(std::io::BufWriter::new(f))
        }
        None => None,
    };
    let live = !json && std::io::stdout().is_terminal();
    let started = Instant::now();
    let mut sampler = Sampler::new().with_top(args.top);
    let mut taken = 0u64;
    loop {
        std::thread::sleep(interval);
        let sample = sampler.sample();
        taken += 1;
        if let Some(w) = record.as_mut() {
            serde_json::to_writer(&mut *w, &sample)?;
            w.write_all(b"\n")?;
            w.flush().context("Aufzeichnung schreiben")?;
        }
        if json {
            println!("{}", serde_json::to_string(&sample)?);
        } else {
            if live {
                print!("\x1b[H\x1b[2J");
            }
            render(&sample, started.elapsed(), args.interval, args.record.is_some());
        }
        std::io::stdout().flush()?;
        if args.count.is_some_and(|n| taken >= n) {
            return Ok(0);
        }
    }
}

fn pct(f: &Fact<f64>) -> String {
    f.show(|v| format!("{v:.0} %"))
}

fn bytes(f: &Fact<u64>) -> String {
    f.show(|b| human_bytes(*b))
}

/// Balken aus 20 Zeichen für 0–100 %.
fn bar(f: &Fact<f64>) -> String {
    let Some(v) = f.get() else { return " ".repeat(22) };
    let filled = ((v / 100.0) * 20.0).round().clamp(0.0, 20.0) as usize;
    let s = format!("[{}{}]", "█".repeat(filled), "░".repeat(20 - filled));
    if *v >= 90.0 {
        ui::red(&s)
    } else if *v >= 60.0 {
        ui::yellow(&s)
    } else {
        ui::green(&s)
    }
}

fn render(s: &Sample, elapsed: Duration, interval: f64, recording: bool) {
    let secs = elapsed.as_secs();
    let rec = if recording { " · zeichnet auf" } else { "" };
    println!(
        "{}  {}",
        ui::bold("LLM Craft Monitor"),
        ui::dim(&format!("Laufzeit {}:{:02} · alle {interval} s{rec} · Strg+C beendet", secs / 60, secs % 60))
    );
    println!();
    println!(
        "CPU   {:>5}  {}  {} logische Kerne",
        pct(&s.cpu.total_percent),
        bar(&s.cpu.total_percent),
        s.cpu.logical_cores
    );
    if !s.cpu.total_percent.is_known() {
        ui::hint(&s.cpu.total_percent.explain(|_| String::new()));
    }
    let ram_used = match (s.memory.total_bytes.get(), s.memory.available_bytes.get()) {
        (Some(t), Some(a)) => Fact::known(t.saturating_sub(*a)),
        _ => Fact::unknown("RAM nicht auslesbar"),
    };
    let ram_pct = match (ram_used.get(), s.memory.total_bytes.get()) {
        (Some(u), Some(t)) if *t > 0 => Fact::known(*u as f64 / *t as f64 * 100.0),
        _ => Fact::unknown("RAM nicht auslesbar"),
    };
    println!("RAM   {:>5}  {}  {} von {}", pct(&ram_pct), bar(&ram_pct), bytes(&ram_used), bytes(&s.memory.total_bytes));
    for g in &s.gpus {
        let vram_pct = match (g.gpu.vram_used_bytes.get(), g.gpu.vram_total_bytes.get()) {
            (Some(u), Some(t)) if *t > 0 => Fact::known(*u as f64 / *t as f64 * 100.0),
            _ => Fact::unknown("VRAM nicht auslesbar"),
        };
        println!();
        println!("{}", ui::bold(&g.gpu.name));
        println!("  Last  {:>5}  {}", pct(&g.utilization_percent), bar(&g.utilization_percent));
        println!(
            "  VRAM  {:>5}  {}  {} von {}",
            pct(&vram_pct),
            bar(&vram_pct),
            bytes(&g.gpu.vram_used_bytes),
            bytes(&g.gpu.vram_total_bytes)
        );
        // Etwas geteilter Speicher ist normal (Fenster, Browser). Auffällig wird
        // er erst, wenn der eigene VRAM fast voll ist: Dann lagert der Treiber aus.
        let shared = g.gpu.shared_used_bytes.get().copied().unwrap_or(0);
        let full = vram_pct.get().is_some_and(|v| *v >= 90.0);
        if full && shared >= 256 << 20 {
            ui::warn(&format!(
                "VRAM fast voll und {} Grafikspeicher im System-RAM. Liegt ein Modell darin, läuft es deutlich langsamer.",
                human_bytes(shared)
            ));
        } else if shared > 0 {
            println!("  {}", ui::dim(&format!("im System-RAM: {}", human_bytes(shared))));
        }
    }
    if s.gpus.is_empty() {
        println!();
        ui::hint("keine GPU erkannt");
    }

    println!();
    let rows: Vec<Vec<String>> = s
        .processes
        .iter()
        .map(|p| {
            let role = match p.role {
                ProcessRole::Llmcraft => ui::green("LLM Craft"),
                ProcessRole::Inference => ui::yellow("Inferenz"),
                ProcessRole::Other => String::new(),
            };
            vec![
                p.pid.to_string(),
                if p.count > 1 { format!("{} ({})", p.name, p.count) } else { p.name.clone() },
                role,
                pct(&p.cpu_percent),
                pct(&p.gpu_percent),
                bytes(&p.vram_bytes),
                bytes(&p.shared_bytes),
                bytes(&p.ram_bytes),
            ]
        })
        .collect();
    if rows.is_empty() {
        ui::hint("keine Werte je Prozess");
    } else {
        ui::table(&["PID", "Prozess", "Rolle", "CPU", "GPU", "VRAM", "ausgelagert", "RAM"], &rows);
    }
    if let Some(n) = &s.note {
        println!();
        println!("{}", ui::dim(n));
    }
}
