//! Bibliothek: die Modelle aller Backends als Karten, mit Filter nach Name
//! und Backend. Ein Klick auf „Chatten“ öffnet das Modell im Chat.

use crate::app::{backend_name, ghost, primary_icon, soft, Core, Request, View};
use crate::kit;
use crate::state::Loadable;
use craft::theme::variant::Tone;
use craft::ui::choice::Segmented;
use craft::ui::contract::{Bind, Entry, Props as _, Show as _, Sizing};
use craft::ui::display::{Badge, Spinner, Text};
use craft::ui::text::TextField;
use egui::Ui;
use llmc_core::human_bytes;
use llmc_engine::{ModelEntry, ModelState};

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Filter {
    #[default]
    All,
    LlamaCpp,
    Ollama,
    LmStudio,
}

impl Filter {
    fn matches(self, backend: &str) -> bool {
        match self {
            Filter::All => true,
            Filter::LlamaCpp => backend == "llamacpp",
            Filter::Ollama => backend == "ollama",
            Filter::LmStudio => backend == "lmstudio",
        }
    }
}

pub struct Library {
    core: Core,
    filter: String,
    backend: Filter,
}

const CARD_MIN_W: f32 = 300.0;

impl Library {
    pub fn new(core: Core) -> Self {
        Library { core, filter: String::new(), backend: Filter::All }
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        egui::ScrollArea::vertical().id_salt("library").auto_shrink([false, false]).show(ui, |ui| {
            egui::Frame::new().inner_margin(egui::Margin::same(kit::PAGE_PAD)).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.page(ui);
            });
        });
    }

    fn page(&mut self, ui: &mut Ui) {
        let models = self.core.models.get();
        let subtitle = match &models {
            Loadable::Ready(l) => match l.models.len() {
                0 => "Noch keine Modelle auf diesem Rechner".to_string(),
                1 => "1 Modell auf diesem Rechner".to_string(),
                n => format!("{n} Modelle auf diesem Rechner"),
            },
            _ => "Modelle werden gelesen …".to_string(),
        };
        let core = self.core.clone();
        let filter = &mut self.filter;
        kit::page_header(ui, "Bibliothek", &subtitle, 400.0, |ui| {
            ui.allocate_ui(egui::vec2(240.0, 32.0), |ui| {
                TextField::search("Filter", Bind::bound(filter)).placeholder("Modelle filtern").sizing(Sizing::FillWidth).show(ui);
            });
            if ghost(ui, "refresh", "Aktualisieren") {
                core.refresh_models();
                core.refresh_health();
            }
        });

        let list = match models {
            Loadable::Idle | Loadable::Loading => {
                ui.vertical_centered(|ui| {
                    ui.add_space(60.0);
                    Spinner::new().show(ui);
                });
                return;
            }
            Loadable::Failed(e) => {
                craft::ui::notices::Notice::new(Tone::Bad, e).show(ui);
                return;
            }
            Loadable::Ready(list) => list,
        };

        if list.models.is_empty() {
            let core = self.core.clone();
            kit::empty_state(
                ui,
                "layers",
                "Noch keine Modelle",
                "Lade ein GGUF-Modell von Hugging Face herunter oder starte Ollama bzw. LM Studio – deren Modelle erscheinen hier automatisch.",
                |ui| {
                    if primary_icon(ui, "globe", "Modelle entdecken", true) {
                        core.ask(Request::Go(View::Discover));
                    }
                },
            );
            self.offline_hint(ui, &list.errors);
            return;
        }

        // Filter nach Backend, nur die vorhandenen anbieten
        let has = |b: &str| list.models.iter().any(|m| m.backend == b);
        let mut entries = vec![Entry::new(Filter::All, "Alle")];
        if has("llamacpp") {
            entries.push(Entry::new(Filter::LlamaCpp, "llama.cpp"));
        }
        if has("ollama") {
            entries.push(Entry::new(Filter::Ollama, "Ollama"));
        }
        if has("lmstudio") {
            entries.push(Entry::new(Filter::LmStudio, "LM Studio"));
        }
        if entries.len() > 2 {
            Segmented::new("Backend", Bind::bound(&mut self.backend), &entries).show(ui);
            ui.add_space(kit::GAP);
        }

        let needle = self.filter.to_lowercase();
        let shown: Vec<&ModelEntry> = list
            .models
            .iter()
            .filter(|m| self.backend.matches(m.backend))
            .filter(|m| needle.is_empty() || m.full_name().to_lowercase().contains(&needle))
            .collect();
        if shown.is_empty() {
            Text::new("Kein Modell passt zum Filter.").shade(craft::ui::display::Shade::Muted).show(ui);
        }

        let avail = ui.available_width();
        let cols = (((avail + kit::GAP) / (CARD_MIN_W + kit::GAP)).floor() as usize).clamp(1, 4);
        let card_w = ((avail - kit::GAP * (cols - 1) as f32) / cols as f32).floor();
        let mut open = None;
        for chunk in shown.chunks(cols) {
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = kit::GAP;
                for m in chunk {
                    ui.allocate_ui_with_layout(egui::vec2(card_w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                        ui.set_width(card_w);
                        if model_card(ui, m) {
                            open = Some(m.full_name());
                        }
                    });
                }
            });
            ui.add_space(kit::GAP);
        }
        if let Some(m) = open {
            self.core.ask(Request::Chat(m));
        }
        self.offline_hint(ui, &list.errors);
    }

    /// Nicht laufende Backends sind normal: ein ruhiger Hinweis statt Warnungen.
    fn offline_hint(&self, ui: &mut Ui, errors: &[(String, String)]) {
        if errors.is_empty() {
            return;
        }
        let names: Vec<&str> = errors.iter().map(|(b, _)| backend_name(b)).collect();
        let text = match names.len() {
            1 => format!("{} läuft nicht – seine Modelle fehlen in der Liste.", names[0]),
            _ => format!("{} laufen nicht – ihre Modelle fehlen in der Liste.", names.join(" und ")),
        };
        ui.add_space(kit::GAP);
        ui.horizontal(|ui| {
            kit::show_icon(ui, "info");
            Text::new(text).shade(craft::ui::display::Shade::Muted).show(ui);
            if ui.link("Details unter System").clicked() {
                self.core.ask(Request::Go(View::System));
            }
        });
    }
}

/// Eine Modellkarte. Liefert `true`, wenn „Chatten“ geklickt wurde.
fn model_card(ui: &mut Ui, m: &ModelEntry) -> bool {
    let mut open = false;
    kit::card(ui, |ui| {
        ui.set_min_height(150.0);
        ui.horizontal(|ui| {
            let w = ui.available_width() - if m.state == ModelState::Loaded { 76.0 } else { 0.0 };
            ui.allocate_ui_with_layout(egui::vec2(w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                ui.set_width(w);
                Text::new(kit::ellipsize_middle(&display_name(m), 44)).role(craft::theme::TypeRole::BodyStrong).tooltip(m.full_name()).show(ui);
                let mut sub = backend_name(m.backend).to_string();
                if let Some(a) = m.architecture.get() {
                    sub.push_str(" · ");
                    sub.push_str(a);
                }
                Text::new(sub).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
            });
            if m.state == ModelState::Loaded {
                Badge::new("geladen").variant(soft(Tone::Good)).tooltip("Im Speicher, antwortet sofort").show(ui);
            }
        });
        ui.add_space(10.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(6.0, 6.0);
            if let Some(p) = m.parameter_size.get() {
                kit::chip(ui, p.clone());
            }
            if let Some(q) = m.quantization.get() {
                kit::chip(ui, q.clone());
            }
            if let Some(b) = m.disk_bytes.get() {
                kit::chip(ui, human_bytes(*b));
            }
            if let Some(c) = m.context_length.get() {
                kit::chip(ui, format!("{} Kontext", short_tokens(*c)));
            }
            if m.thinking.get() == Some(&true) {
                kit::chip(ui, "denkt");
            }
            if m.tools.get() == Some(&true) {
                kit::chip(ui, "Werkzeuge");
            }
        });
        ui.add_space(14.0);
        open = primary_icon(ui, "note", "Chatten", true);
    });
    open
}

/// Der Name ohne Dateiendung und Pfad.
pub fn display_name(m: &ModelEntry) -> String {
    let id = m.id.rsplit(['/', '\\']).next().unwrap_or(&m.id);
    id.trim_end_matches(".gguf").to_string()
}

/// 32768 → „32K“.
pub fn short_tokens(n: u64) -> String {
    if n >= 1024 && n % 1024 == 0 {
        format!("{}K", n / 1024)
    } else if n >= 1000 {
        format!("{}K", n / 1000)
    } else {
        n.to_string()
    }
}
