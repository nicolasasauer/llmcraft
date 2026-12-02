//! `doctor`: prüft der Reihe nach, was fehlt, und nennt es beim Namen.
//! Ein fehlendes Backend ist kein Abbruchgrund; der Rest funktioniert weiter.

use crate::ui;
use anyhow::Result;
use llmc_core::{human_bytes, paths};
use llmc_engine::{BackendHealth, Engine};
use llmc_hw::{GpuReport, Memory};
use serde::Serialize;

const GIB: u64 = 1 << 30;

#[derive(Serialize)]
struct Report {
    backends: Vec<BackendHealth>,
    gpus: GpuReport,
    memory: Memory,
    models_dir: String,
    local_models: usize,
    shared_dirs: Vec<String>,
    huggingface_reachable: bool,
    hf_token_set: bool,
    research: llmc_web::ResearchHealth,
}

pub async fn run(json: bool) -> Result<i32> {
    let engine = Engine::with_defaults();
    let web = llmc_web::Config::from_env();
    let (backends, hf, local, research) = tokio::join!(
        engine.health(),
        hf_reachable(),
        tokio::task::spawn_blocking(llmc_engine::local_models),
        llmc_web::health(&web)
    );
    let gpus = tokio::task::spawn_blocking(llmc_hw::gpus).await?;
    let memory = llmc_hw::memory();
    let local = local.map(|l| l.len()).unwrap_or(0);
    let report = Report {
        backends,
        gpus,
        memory,
        models_dir: paths::models_dir().display().to_string(),
        local_models: local,
        shared_dirs: paths::foreign_model_dirs().iter().map(|(_, p)| p.display().to_string()).collect(),
        huggingface_reachable: hf.is_ok(),
        hf_token_set: std::env::var("HF_TOKEN").is_ok_and(|t| !t.trim().is_empty()),
        research,
    };
    let any_backend = report.backends.iter().any(|b| b.reachable);
    if json {
        ui::print_json(&report)?;
        return Ok(if any_backend { 0 } else { 1 });
    }

    ui::section("Backends");
    for b in &report.backends {
        let version = b.version.as_deref().map(|v| format!(" {v}")).unwrap_or_default();
        let msg = b.message.as_deref().map(|m| format!(" – {m}")).unwrap_or_default();
        if b.reachable {
            ui::ok(&format!("{}{version}{msg}", b.backend));
        } else if b.backend != llmc_engine::NATIVE {
            // Fremde Backends sind optional: nur als Hinweis, nicht als Warnung.
            ui::hint(&format!("{} (optional) nicht verfügbar{msg}", b.backend));
        } else {
            ui::warn(&format!("{} nicht verfügbar{msg}", b.backend));
            if let Some(h) = &b.hint {
                ui::hint(h);
            }
        }
    }

    ui::section("GPU");
    if report.gpus.gpus.is_empty() {
        ui::warn(&format!("keine GPU erkannt: {}", report.gpus.note.clone().unwrap_or_default()));
    }
    let primary = report.gpus.primary().map(|g| g.name.clone());
    for g in &report.gpus.gpus {
        let mark = if Some(&g.name) == primary.as_ref() && report.gpus.gpus.len() > 1 { " · Inferenz-GPU" } else { "" };
        ui::ok(&format!(
            "{}: {} VRAM, {} belegt, Quelle: {}{mark}",
            g.name,
            g.vram_total_bytes.show(|b| human_bytes(*b)),
            g.vram_used_bytes.explain(|b| human_bytes(*b)),
            g.source
        ));
        // Stiller Überlauf: Treiber legt VRAM-Überhang im System-RAM ab.
        if let (Some(&shared), Some(&total)) = (g.shared_used_bytes.get(), g.vram_total_bytes.get()) {
            if shared >= GIB && total >= 2 * GIB {
                ui::warn(&format!("{} belegen {} geteilten Speicher im System-RAM", g.name, human_bytes(shared)));
                ui::hint("läuft dort ein Modell, ist es deutlich langsamer – kleinerer Kontext oder kleinere Quantisierung hilft");
            }
        }
    }

    ui::section("Speicher");
    ui::ok(&format!(
        "Arbeitsspeicher: {} frei von {}",
        report.memory.available_bytes.explain(|b| human_bytes(*b)),
        report.memory.total_bytes.show(|b| human_bytes(*b))
    ));

    ui::section("Modelle");
    ui::ok(&format!("Modellordner: {}", report.models_dir));
    for d in &report.shared_dirs {
        ui::ok(&format!("mitgenutzt: {d}"));
    }
    ui::ok(&format!("{} lokale GGUF-Modelle", report.local_models));

    ui::section("Hugging Face");
    match hf {
        Ok(()) => ui::ok("erreichbar"),
        Err(e) => ui::warn(&format!("nicht erreichbar: {e}")),
    }
    if report.hf_token_set {
        ui::ok("HF_TOKEN gesetzt (für geschützte Repos)");
    } else {
        ui::hint("für geschützte Repos (z. B. Llama, Gemma) HF_TOKEN setzen");
    }

    ui::section("Recherche");
    let r = &report.research;
    match (&r.searxng, r.searxng_reachable.get()) {
        // Gesetzt, aber keine gültige Adresse.
        (None, Some(false)) => ui::warn(r.searxng_reachable.note.as_deref().unwrap_or("Adresse ungültig")),
        (None, _) => ui::hint(&format!(
            "Websuche aus – {} auf eine lokale SearXNG-Instanz setzen (z. B. http://localhost:8888)",
            llmc_web::ENV_SEARXNG
        )),
        (Some(url), Some(true)) => ui::ok(&format!("SearXNG erreichbar: {url}")),
        (Some(url), _) => ui::warn(&format!(
            "SearXNG unter {url} nicht erreichbar: {}",
            r.searxng_reachable.note.as_deref().unwrap_or("unbekannter Grund")
        )),
    }
    if r.fetch_enabled {
        ui::ok(&format!("Seitenabruf freigegeben ({})", llmc_web::ENV_FETCH));
    } else {
        ui::hint(&format!("Seitenabruf aus – mit {}=1 freigeben", llmc_web::ENV_FETCH));
    }

    if !any_backend {
        println!();
        ui::fail("kein Backend verfügbar – mindestens eines der Backends oben einrichten");
        return Ok(1);
    }
    Ok(0)
}

async fn hf_reachable() -> Result<(), String> {
    let client = reqwest_client();
    match client.get("https://huggingface.co/api/models?limit=1").send().await {
        Ok(r) if r.status().is_success() => Ok(()),
        Ok(r) => Err(format!("HTTP {}", r.status())),
        Err(e) => Err(e.to_string()),
    }
}

fn reqwest_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .user_agent(concat!("llmcraft-cli/", env!("CARGO_PKG_VERSION")))
        .build()
        .expect("HTTP-Client")
}
