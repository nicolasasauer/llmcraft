//! System: was `llmcraft-cli doctor` prüft, als Übersicht in Karten.

use crate::app::{backend_name, ghost, soft, Core};
use crate::kit::{self, Pal};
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
        egui::ScrollArea::vertical().id_salt("system").auto_shrink([false, false]).show(ui, |ui| {
            egui::Frame::new().inner_margin(egui::Margin::same(kit::PAGE_PAD)).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.page(ui);
            });
        });
    }

    fn page(&mut self, ui: &mut Ui) {
        let core = self.core.clone();
        kit::page_header(ui, "System", "Backends, Hardware und Ordner – was LLM Craft auf diesem Rechner vorfindet", 160.0, |ui| {
            if ghost(ui, "refresh", "Neu prüfen") {
                core.refresh_health();
                core.refresh_models();
            }
        });

        let wide = ui.available_width() > 860.0;
        if wide {
            let w = ((ui.available_width() - kit::GAP) / 2.0).floor();
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = kit::GAP;
                ui.allocate_ui_with_layout(egui::vec2(w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                    ui.set_width(w);
                    self.backends(ui);
                });
                ui.allocate_ui_with_layout(egui::vec2(w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                    ui.set_width(w);
                    self.hardware(ui);
                    ui.add_space(kit::GAP);
                    self.folders(ui);
                });
            });
        } else {
            self.backends(ui);
            ui.add_space(kit::GAP);
            self.hardware(ui);
            ui.add_space(kit::GAP);
            self.folders(ui);
        }
    }

    fn backends(&self, ui: &mut Ui) {
        let pal = Pal::of(ui);
        kit::card(ui, |ui| {
            card_title(ui, "Backends", "Woher die Modelle kommen und wer sie ausführt");
            match self.core.health.get() {
                Loadable::Ready(list) => {
                    for (i, b) in list.iter().enumerate() {
                        if i > 0 {
                            ui.add_space(6.0);
                            kit::divider(ui);
                            ui.add_space(6.0);
                        }
                        ui.horizontal(|ui| {
                            kit::dot(ui, if b.reachable { pal.good } else { pal.faint });
                            Text::new(backend_name(b.backend)).role(craft::theme::TypeRole::BodyStrong).show(ui);
                            if let Some(v) = &b.version {
                                Text::new(v.clone()).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if b.reachable {
                                    Badge::new("bereit").variant(soft(Tone::Good)).show(ui);
                                } else {
                                    Badge::new("nicht verfügbar").variant(soft(Tone::Neutral)).show(ui);
                                }
                            });
                        });
                        if let Some(m) = &b.message {
                            ui.horizontal(|ui| {
                                ui.add_space(18.0);
                                Text::new(m.clone()).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
                            });
                        }
                        if let Some(h) = &b.hint {
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.add_space(18.0);
                                ui.vertical(|ui| {
                                    kit::well(ui, |ui| {
                                        Text::new(h.clone()).role(craft::theme::TypeRole::Caption).show(ui);
                                    });
                                });
                            });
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
        });
    }

    fn hardware(&self, ui: &mut Ui) {
        kit::card(ui, |ui| {
            card_title(ui, "Hardware", "Grafik- und Arbeitsspeicher, alle zwei Sekunden gelesen");
            match self.core.hw.get() {
                Some(hw) => {
                    if hw.gpus.gpus.is_empty() {
                        Notice::new(Tone::Warn, format!("Keine GPU erkannt. {}", hw.gpus.note.clone().unwrap_or_default())).show(ui);
                        ui.add_space(8.0);
                    }
                    let primary = hw.gpus.primary().map(|g| g.name.clone());
                    for g in &hw.gpus.gpus {
                        ui.horizontal(|ui| {
                            Text::new(g.name.clone()).role(craft::theme::TypeRole::BodyStrong).show(ui);
                            if Some(&g.name) == primary.as_ref() && hw.gpus.gpus.len() > 1 {
                                Badge::new("für Modelle").variant(soft(Tone::Accent)).tooltip("Die Karte mit dem meisten eigenen Grafikspeicher").show(ui);
                            }
                        });
                        let total = g.vram_total_bytes.get().copied();
                        let used = g.vram_used_bytes.get().copied();
                        let (value, frac) = match (used, total) {
                            (Some(u), Some(t)) => (format!("{} von {} belegt", human_bytes(u), human_bytes(t)), Some(u as f32 / t.max(1) as f32)),
                            _ => (g.vram_used_bytes.explain(|b| human_bytes(*b)), None),
                        };
                        kit::meter(ui, "Grafikspeicher", &value, frac);
                        if let Some(&s) = g.shared_used_bytes.get() {
                            if s > 0 {
                                Text::new(format!("{} im System-RAM ausgelagert", human_bytes(s))).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
                            }
                        }
                        Text::new(format!("Quelle: {}", g.source)).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Faint).show(ui);
                        ui.add_space(12.0);
                    }
                    let total = hw.memory.total_bytes.get().copied();
                    let avail = hw.memory.available_bytes.get().copied();
                    let (value, frac) = match (avail, total) {
                        (Some(a), Some(t)) => (format!("{} frei von {}", human_bytes(a), human_bytes(t)), Some(1.0 - a as f32 / t.max(1) as f32)),
                        _ => (hw.memory.available_bytes.explain(|b| human_bytes(*b)), None),
                    };
                    kit::meter(ui, "Arbeitsspeicher", &value, frac);
                }
                None => {
                    Spinner::new().show(ui);
                }
            }
        });
    }

    fn folders(&self, ui: &mut Ui) {
        kit::card(ui, |ui| {
            card_title(ui, "Ordner", "Wo Modelle liegen");
            path_row(ui, "Eigene Modelle", &paths::models_dir().display().to_string());
            for (name, d) in paths::foreign_model_dirs() {
                path_row(ui, &format!("{name} (mitgenutzt)"), &d.display().to_string());
            }
            if std::env::var("HF_TOKEN").map(|t| t.trim().is_empty()).unwrap_or(true) {
                ui.add_space(8.0);
                Notice::new(Tone::Info, "Für geschützte Repos (z. B. Llama, Gemma) die Umgebungsvariable HF_TOKEN setzen.").show(ui);
            }
        });
    }
}

fn card_title(ui: &mut Ui, title: &str, subtitle: &str) {
    Text::new(title.to_string()).role(craft::theme::TypeRole::Heading).show(ui);
    Text::new(subtitle.to_string()).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
    ui.add_space(12.0);
}

fn path_row(ui: &mut Ui, label: &str, path: &str) {
    Text::new(label.to_string()).role(craft::theme::TypeRole::Label).show(ui);
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        kit::show_icon(ui, "folder");
        let w = (ui.available_width() - 110.0).max(60.0);
        ui.allocate_ui_with_layout(egui::vec2(w, 20.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
            ui.set_max_width(w);
            ui.add(egui::Label::new(egui::RichText::new(path).monospace().size(12.0)).selectable(true).truncate()).on_hover_text(path);
        });
        if ghost(ui, "copy", "Kopieren") {
            ui.ctx().copy_text(path.to_string());
        }
    });
    ui.add_space(8.0);
}
