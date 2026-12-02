//! `doctor`: prüft der Reihe nach, was fehlt, und nennt es beim Namen.
//! Ein fehlendes Backend ist kein Abbruchgrund; der Rest funktioniert weiter.

use crate::ui;
use anyhow::Result;
use llmc_commands::secrets::TokenSource;
use llmc_commands::{Ctx, DoctorArgs};
use llmc_core::human_bytes;
use llmc_l10n::{fp, t};

const GIB: u64 = 1 << 30;

pub async fn run(ctx: &Ctx, json: bool) -> Result<i32> {
    let report = llmc_commands::doctor(ctx, DoctorArgs::default()).await?;
    let any_backend = report.any_backend();
    if json {
        ui::print_json(&report)?;
        return Ok(if any_backend { 0 } else { 1 });
    }

    ui::section(t("Backends"));
    for b in &report.backends {
        let version = b.version.as_deref().map(|v| format!(" {v}")).unwrap_or_default();
        let msg = b.message.as_deref().map(|m| format!(" – {m}")).unwrap_or_default();
        if b.reachable {
            ui::ok(&format!("{}{version}{msg}", b.backend));
        } else if b.backend != llmc_engine::NATIVE {
            // Fremde Backends sind optional: nur als Hinweis, nicht als Warnung.
            ui::hint(&format!("{}{msg}", fp("{backend} (optional) is not available", &[("backend", b.backend)])));
        } else {
            ui::warn(&format!("{}{msg}", fp("{backend} is not available", &[("backend", b.backend)])));
            if let Some(h) = &b.hint {
                ui::hint(h);
            }
        }
    }

    ui::section(t("GPU"));
    if report.gpus.gpus.is_empty() {
        ui::warn(&fp("no GPU found: {reason}", &[("reason", &report.gpus.note.clone().unwrap_or_default())]));
    }
    let primary = report.gpus.primary().map(|g| g.name.clone());
    for g in &report.gpus.gpus {
        let mut line = fp(
            "{gpu}: {total} VRAM, {used} in use, source: {source}",
            &[
                ("gpu", &g.name),
                ("total", &g.vram_total_bytes.show(|b| human_bytes(*b))),
                ("used", &g.vram_used_bytes.explain(|b| human_bytes(*b))),
                ("source", &g.source.to_string()),
            ],
        );
        if Some(&g.name) == primary.as_ref() && report.gpus.gpus.len() > 1 {
            line.push_str(" · ");
            line.push_str(t("inference GPU"));
        }
        ui::ok(&line);
        // Stiller Überlauf: Treiber legt VRAM-Überhang im System-RAM ab.
        if let (Some(&shared), Some(&total)) = (g.shared_used_bytes.get(), g.vram_total_bytes.get())
            && shared >= GIB
            && total >= 2 * GIB
        {
            ui::warn(&fp("{gpu} uses {size} of shared memory in system RAM", &[("gpu", &g.name), ("size", &human_bytes(shared))]));
            ui::hint(t("a model that runs there is much slower – a shorter context or a smaller quantization helps"));
        }
    }

    ui::section(t("Memory"));
    ui::ok(&fp(
        "Main memory: {free} free of {total}",
        &[
            ("free", &report.memory.available_bytes.explain(|b| human_bytes(*b))),
            ("total", &report.memory.total_bytes.show(|b| human_bytes(*b))),
        ],
    ));

    ui::section(t("Models"));
    ui::ok(&fp("Model folder: {path}", &[("path", &report.models_dir)]));
    for d in &report.shared_dirs {
        ui::ok(&fp("also used: {path}", &[("path", d)]));
    }
    ui::ok(&fp("{n} local GGUF models", &[("n", &report.local_models.to_string())]));

    ui::section(t("Settings"));
    match &report.settings_file {
        Some(p) => ui::ok(&fp("Settings: {path}", &[("path", p)])),
        None => ui::hint(t("settings are kept in memory only")),
    }
    ui::ok(&fp("Chats: {path}", &[("path", &report.chats_dir)]));

    ui::section("Hugging Face");
    match &report.huggingface_error {
        None => ui::ok(t("reachable")),
        Some(e) => ui::warn(&fp("not reachable: {reason}", &[("reason", e)])),
    }
    match report.hf_token.source {
        TokenSource::Environment => ui::ok(t("token from HF_TOKEN (for gated repos)")),
        TokenSource::Keychain => ui::ok(t("token from the keychain (for gated repos)")),
        TokenSource::None => ui::hint(t("for gated repos (e.g. Llama, Gemma) store a token: llmcraft-cli token set")),
    }
    if let Some(e) = &report.hf_token.keychain_error {
        ui::hint(&fp("the keychain cannot be read: {reason}", &[("reason", e)]));
    }

    if !any_backend {
        println!();
        ui::fail(t("no backend is available – set up at least one of the backends above"));
        return Ok(1);
    }
    Ok(0)
}
