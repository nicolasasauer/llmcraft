//! System: was `llmcraft-cli doctor` prüft, als Ansicht.

use crate::app::{button, card, card_with, muted, page, row, Core};
use crate::state::Loadable;
use craft::theme::variant::Tone;
use craft::ui::contract::{Props as _, Show as _, ShowContainer as _};
use craft::ui::display::{Badge, Elide, Shade, Spinner, Text};
use craft::ui::form::{Field, FieldGroup};
use craft::ui::notices::Notice;
use egui::Ui;
use llmc_core::{human_bytes, paths};

pub struct System {
    core: Core,
}

impl System {
    pub fn new(core: Core) -> Self {
        System { core }
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        page(ui, |ui| {
            self.backends(ui);
            self.hardware(ui);
            self.folders(ui);
        });
    }

    fn backends(&mut self, ui: &mut Ui) {
        let mut recheck = false;
        card_with(
            ui,
            "Backends",
            |ui| recheck |= button(ui, "Neu prüfen"),
            |ui| match self.core.health.get() {
                Loadable::Ready(list) => {
                    for b in list {
                        row(
                            ui,
                            ("backend", b.backend),
                            |ui| {
                                let version = b.version.clone().map(|v| format!(" {v}")).unwrap_or_default();
                                Text::new(format!("{}{version}", backend_name(b.backend))).role(craft::theme::TypeRole::BodyStrong).show(ui);
                                if let Some(m) = &b.message {
                                    muted(ui, m.clone());
                                }
                                if let Some(h) = &b.hint {
                                    Text::new(format!("So geht es: {h}")).role(craft::theme::TypeRole::Caption).shade(Shade::Faint).show(ui);
                                }
                            },
                            |ui| {
                                if b.reachable {
                                    Badge::new("bereit").variant(crate::app::soft(Tone::Good)).show(ui);
                                } else if b.backend != llmc_engine::NATIVE {
                                    // Fremde Backends sind optional; ohne sie läuft alles weiter.
                                    Badge::new("optional").variant(crate::app::soft(Tone::Neutral)).show(ui);
                                } else {
                                    Badge::new("fehlt").variant(crate::app::soft(Tone::Warn)).show(ui);
                                }
                            },
                        );
                    }
                }
                Loadable::Failed(e) => {
                    Notice::new(Tone::Bad, e).show(ui);
                }
                _ => {
                    Spinner::new().show(ui);
                }
            },
        );
        if recheck {
            self.core.refresh_health();
            self.core.refresh_models();
        }
    }

    fn hardware(&mut self, ui: &mut Ui) {
        card(ui, "Hardware", |ui| match self.core.hw.get() {
            Some(hw) => {
                if hw.gpus.gpus.is_empty() {
                    Notice::new(Tone::Warn, format!("keine GPU erkannt: {}", hw.gpus.note.clone().unwrap_or_default())).show(ui);
                }
                let primary = hw.gpus.primary().map(|g| g.name.clone());
                for g in &hw.gpus.gpus {
                    row(
                        ui,
                        ("gpu", &g.name),
                        |ui| {
                            Text::new(g.name.clone()).role(craft::theme::TypeRole::BodyStrong).show(ui);
                            muted(
                                ui,
                                format!(
                                    "{} VRAM · {} belegt · {} im System-RAM · Quelle: {}",
                                    g.vram_total_bytes.show(|b| human_bytes(*b)),
                                    g.vram_used_bytes.explain(|b| human_bytes(*b)),
                                    g.shared_used_bytes.explain(|b| human_bytes(*b)),
                                    g.source
                                ),
                            );
                        },
                        |ui| {
                            if Some(&g.name) == primary.as_ref() && hw.gpus.gpus.len() > 1 {
                                Badge::new("Inferenz-GPU").variant(crate::app::soft(Tone::Accent)).show(ui);
                            }
                        },
                    );
                }
                row(
                    ui,
                    "ram",
                    |ui| {
                        Text::new("Arbeitsspeicher").role(craft::theme::TypeRole::BodyStrong).show(ui);
                        muted(
                            ui,
                            format!(
                                "{} frei von {}",
                                hw.memory.available_bytes.explain(|b| human_bytes(*b)),
                                hw.memory.total_bytes.show(|b| human_bytes(*b))
                            ),
                        );
                    },
                    |_| {},
                );
            }
            None => {
                Spinner::new().show(ui);
            }
        });
    }

    fn folders(&mut self, ui: &mut Ui) {
        card(ui, "Ordner", |ui| {
            FieldGroup::new("Ordner").show(ui, |ui, _| {
                Field::new("Modelle").show(ui, |ui, _| {
                    Text::new(paths::models_dir().display().to_string()).elide(Elide::Path).show(ui);
                });
                for (i, (_, d)) in paths::foreign_model_dirs().into_iter().enumerate() {
                    Field::new("Mitgenutzt").id_salt(("foreign", i)).show(ui, |ui, _| {
                        Text::new(d.display().to_string()).elide(Elide::Path).show(ui);
                    });
                }
            });
            if std::env::var("HF_TOKEN").map(|t| t.trim().is_empty()).unwrap_or(true) {
                Notice::new(Tone::Info, "Für geschützte Repos (z. B. Llama, Gemma) die Umgebungsvariable HF_TOKEN setzen.").show(ui);
            }
        });
    }
}

/// Der Name eines Backends, wie man ihn kennt.
fn backend_name(b: &str) -> &str {
    match b {
        "llmcraft" => "LLM Craft (eigene Engine)",
        "llamacpp" => "llama.cpp",
        "ollama" => "Ollama",
        "lmstudio" => "LM Studio",
        other => other,
    }
}
