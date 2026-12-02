//! `models`: alle Modelle aller Backends in einer Liste.

use crate::ui;
use anyhow::Result;
use llmc_commands::{Ctx, ModelsArgs};
use llmc_core::human_bytes;
use llmc_engine::ModelState;
use llmc_l10n::{fp, t};

pub async fn run(ctx: &Ctx, backend: Option<String>, json: bool) -> Result<i32> {
    let list = llmc_commands::models(ctx, ModelsArgs { backend }).await?;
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
                if m.state == ModelState::Loaded { ui::green(t("loaded")) } else { String::new() },
                m.parameter_size.show(|s| s.clone()),
                m.quantization.show(|s| s.clone()),
                m.disk_bytes.show(|b| human_bytes(*b)),
                m.context_length.show(|c| c.to_string()),
                m.architecture.show(|s| s.clone()),
            ]
        })
        .collect();
    if rows.is_empty() {
        println!("{}", t("No models found."));
    } else {
        ui::table(&[t("Model"), "", t("Size"), t("Quant"), t("File"), t("Context"), t("Architecture")], &rows);
    }
    for (b, e) in &list.errors {
        println!("{}", ui::yellow(&fp("{backend} cannot be reached: {reason}", &[("backend", b), ("reason", e)])));
    }
    Ok(0)
}
