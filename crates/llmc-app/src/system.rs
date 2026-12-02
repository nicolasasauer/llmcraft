//! System: was `llmcraft-cli doctor` prüft, als Ansicht.

use crate::app::{button, Core};
use crate::state::Loadable;
use craft::theme::variant::Tone;
use craft::ui::contract::{Props as _, Show as _};
use craft::ui::display::{Badge, Spinner, Text};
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
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.horizontal(|ui| {
                Text::new("Backends").role(craft::theme::TypeRole::Heading).show(ui);
                if button(ui, "Neu prüfen") {
                    self.core.refresh_health();
                    self.core.refresh_models();
                }
            });
            match self.core.health.get() {
                Loadable::Ready(list) => {
                    for b in list {
                        ui.horizontal(|ui| {
                            if b.reachable {
                                Badge::new("bereit").variant(crate::app::soft(Tone::Good)).show(ui);
                            } else if b.backend != llmc_engine::NATIVE {
                                // Fremde Backends sind optional; ohne sie läuft alles weiter.
                                Badge::new("optional").variant(crate::app::soft(Tone::Neutral)).show(ui);
                            } else {
                                Badge::new("fehlt").variant(crate::app::soft(Tone::Warn)).show(ui);
                            }
                            let version = b.version.clone().map(|v| format!(" {v}")).unwrap_or_default();
                            Text::new(format!("{}{version}", b.backend)).role(craft::theme::TypeRole::BodyStrong).show(ui);
                            if let Some(m) = &b.message {
                                Text::new(m.clone()).shade(craft::ui::display::Shade::Muted).show(ui);
                            }
                        });
                        if let Some(h) = &b.hint {
                            Notice::new(Tone::Info, h.clone()).show(ui);
                        }
                    }
                }
                Loadable::Failed(e) => {
                    Notice::new(Tone::Bad, e).show(ui);
                }
                _ => {
                    Spinner::new().show(ui);
                }
            }

            ui.add_space(16.0);
            Text::new("Hardware").role(craft::theme::TypeRole::Heading).show(ui);
            match self.core.hw.get() {
                Some(hw) => {
                    if hw.gpus.gpus.is_empty() {
                        Notice::new(Tone::Warn, format!("keine GPU erkannt: {}", hw.gpus.note.clone().unwrap_or_default())).show(ui);
                    }
                    let primary = hw.gpus.primary().map(|g| g.name.clone());
                    for g in &hw.gpus.gpus {
                        ui.horizontal(|ui| {
                            Text::new(g.name.clone()).role(craft::theme::TypeRole::BodyStrong).show(ui);
                            if Some(&g.name) == primary.as_ref() && hw.gpus.gpus.len() > 1 {
                                Badge::new("Inferenz-GPU").variant(crate::app::soft(Tone::Accent)).show(ui);
                            }
                        });
                        Text::new(format!(
                            "{} VRAM, {} belegt, {} im System-RAM · Quelle: {}",
                            g.vram_total_bytes.show(|b| human_bytes(*b)),
                            g.vram_used_bytes.explain(|b| human_bytes(*b)),
                            g.shared_used_bytes.explain(|b| human_bytes(*b)),
                            g.source
                        ))
                        .shade(craft::ui::display::Shade::Muted)
                        .show(ui);
                    }
                    ui.add_space(6.0);
                    Text::new(format!(
                        "Arbeitsspeicher: {} frei von {}",
                        hw.memory.available_bytes.explain(|b| human_bytes(*b)),
                        hw.memory.total_bytes.show(|b| human_bytes(*b))
                    ))
                    .show(ui);
                }
                None => {
                    Spinner::new().show(ui);
                }
            }

            ui.add_space(16.0);
            Text::new("Ordner").role(craft::theme::TypeRole::Heading).show(ui);
            Text::new(format!("Modelle: {}", paths::models_dir().display())).show(ui);
            for (_, d) in paths::foreign_model_dirs() {
                Text::new(format!("mitgenutzt: {}", d.display())).shade(craft::ui::display::Shade::Muted).show(ui);
            }
            if std::env::var("HF_TOKEN").map(|t| t.trim().is_empty()).unwrap_or(true) {
                ui.add_space(6.0);
                Notice::new(Tone::Info, "Für geschützte Repos (z. B. Llama, Gemma) die Umgebungsvariable HF_TOKEN setzen.").show(ui);
            }
        });
    }
}
