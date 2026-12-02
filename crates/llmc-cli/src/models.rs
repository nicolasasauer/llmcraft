//! `models`: alle Modelle aller Backends in einer Liste.

use crate::ui;
use anyhow::Result;
use llmc_core::human_bytes;
use llmc_engine::{Engine, ModelEntry, ModelState};

/// Wie lange ein geladenes Modell noch bleibt: angeheftet oder Restlaufzeit.
fn hold(m: &ModelEntry) -> String {
    if m.state != ModelState::Loaded {
        return String::new();
    }
    if m.pinned.get() == Some(&true) {
        return "angeheftet".into();
    }
    match m.keep_alive_remaining_s.get() {
        Some(s) => format!("noch {}:{:02}", s / 60, s % 60),
        None => "—".into(),
    }
}

pub async fn run(backend: Option<String>, json: bool) -> Result<i32> {
    let engine = Engine::with_defaults();
    let mut list = engine.list().await;
    if let Some(b) = &backend {
        list.models.retain(|m| m.backend == b);
        list.errors.retain(|(id, _)| id == b);
    }
    if json {
        ui::print_json(&list)?;
        return Ok(0);
    }
    let rows: Vec<Vec<String>> = list
        .models
        .iter()
        .map(|m| {
            vec![
                m.full_name(),
                {
                    let mut tags = Vec::new();
                    if m.state == ModelState::Loaded {
                        tags.push(ui::green("geladen"));
                    }
                    if m.embedding.get() == Some(&true) {
                        tags.push(ui::dim("Embedding"));
                    }
                    tags.join(" ")
                },
                hold(m),
                m.parameter_size.show(|s| s.clone()),
                m.quantization.show(|s| s.clone()),
                m.disk_bytes.show(|b| human_bytes(*b)),
                m.context_length.show(|c| c.to_string()),
                m.architecture.show(|s| s.clone()),
            ]
        })
        .collect();
    if rows.is_empty() {
        println!("Keine Modelle gefunden.");
    } else {
        ui::table(&["Modell", "", "Hält", "Größe", "Quant", "Datei", "Kontext", "Architektur"], &rows);
    }
    for (b, e) in &list.errors {
        println!("{}", ui::yellow(&format!("{b} nicht erreichbar: {e}")));
    }
    Ok(0)
}
