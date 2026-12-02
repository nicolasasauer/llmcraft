//! System: was `llmcraft-cli doctor` prüft, als Übersicht in Karten, dazu die
//! Einstellungen, die für die ganze App gelten (Modellordner, Hugging-Face-Token,
//! Sprache).

use crate::app::{Core, backend_name, button, ghost, primary_icon, soft};
use crate::kit::{self, Pal};
use crate::state::{Loadable, Shared};
use craft::theme::TypeRole;
use craft::theme::variant::Tone;
use craft::ui::contract::{Bind, Entry, Props as _, Show as _, Sizing};
use craft::ui::display::{Badge, Shade, Spinner, Text};
use craft::ui::notices::Notice;
use craft::ui::pickers::Select;
use craft::ui::text::TextField;
use egui::Ui;
use llmc_commands::secrets::{self, TokenSource};
use llmc_commands::{SettingsReport, SettingsSetArgs};
use llmc_core::human_bytes;
use llmc_l10n::{f, t};

/// Ab dieser Breite stehen die Karten in zwei Spalten.
const TWO_COLUMNS_FROM: f32 = 860.0;
/// Einzug der Zeilen unter einem Backend, bis unter dessen Namen.
const BACKEND_INDENT: f32 = 18.0;
/// Platz für den Knopf „Kopieren“ rechts neben einem Pfad.
const COPY_W: f32 = 130.0;
/// Platz für den Knopf rechts neben einem Feld.
const FIELD_BUTTON_W: f32 = 190.0;

pub struct System {
    core: Core,
    language: String,
    models_dir: String,
    token: String,
    /// Ergebnis der letzten Änderung an den Einstellungen.
    saved: Shared<Loadable<SettingsReport>>,
    token_error: Shared<Option<String>>,
}

impl System {
    pub fn new(core: Core) -> Self {
        let prefs = core.cmd.settings.get();
        System {
            core,
            language: prefs.general.language,
            models_dir: prefs.models.dir,
            token: String::new(),
            saved: Shared::default(),
            token_error: Shared::default(),
        }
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
        kit::page_header(ui, t("System"), t("Backends, hardware and folders – what LLM Craft finds on this computer"), 160.0, |ui| {
            if ghost(ui, "refresh", t("Check again")) {
                core.refresh_health();
                core.refresh_models();
            }
        });

        if ui.available_width() > TWO_COLUMNS_FROM {
            let w = ((ui.available_width() - kit::GAP) / 2.0).floor();
            let column = egui::Layout::top_down(egui::Align::Min);
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = kit::GAP;
                ui.allocate_ui_with_layout(egui::vec2(w, 0.0), column, |ui| {
                    ui.set_width(w);
                    self.backends(ui);
                    ui.add_space(kit::GAP);
                    self.hugging_face(ui);
                    ui.add_space(kit::GAP);
                    self.language(ui);
                });
                ui.allocate_ui_with_layout(egui::vec2(w, 0.0), column, |ui| {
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
            ui.add_space(kit::GAP);
            self.hugging_face(ui);
            ui.add_space(kit::GAP);
            self.language(ui);
        }
    }

    fn backends(&self, ui: &mut Ui) {
        let pal = Pal::of(ui);
        kit::card(ui, |ui| {
            card_title(ui, t("Backends"), t("Where the models come from and what runs them"));
            match self.core.health.get() {
                Loadable::Ready(list) => {
                    for (i, b) in list.iter().enumerate() {
                        if i > 0 {
                            ui.add_space(kit::GAP / 2.0);
                            kit::divider(ui);
                            ui.add_space(kit::GAP / 2.0);
                        }
                        ui.horizontal(|ui| {
                            kit::dot(ui, if b.reachable { pal.good } else { pal.faint });
                            Text::new(backend_name(b.backend)).role(TypeRole::BodyStrong).show(ui);
                            if let Some(v) = &b.version {
                                Text::new(v.clone()).role(TypeRole::Caption).shade(Shade::Muted).show(ui);
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if b.reachable {
                                    Badge::new(t("ready")).variant(soft(Tone::Good)).show(ui);
                                } else if b.backend != llmc_engine::NATIVE {
                                    // Fremde Backends sind optional; ohne sie läuft alles weiter.
                                    Badge::new(t("optional")).variant(soft(Tone::Neutral)).show(ui);
                                } else {
                                    Badge::new(t("not available")).variant(soft(Tone::Warn)).show(ui);
                                }
                            });
                        });
                        if let Some(m) = &b.message {
                            ui.horizontal(|ui| {
                                ui.add_space(BACKEND_INDENT);
                                Text::new(m.clone()).role(TypeRole::Caption).shade(Shade::Muted).show(ui);
                            });
                        }
                        if let Some(h) = &b.hint {
                            ui.add_space(kit::GAP / 3.0);
                            ui.horizontal(|ui| {
                                ui.add_space(BACKEND_INDENT);
                                ui.vertical(|ui| {
                                    kit::well(ui, |ui| {
                                        Text::new(h.clone()).role(TypeRole::Caption).show(ui);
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
            card_title(ui, t("Hardware"), t("Graphics and main memory, read every two seconds"));
            let Some(hw) = self.core.hw.get() else {
                Spinner::new().show(ui);
                return;
            };
            if hw.gpus.gpus.is_empty() {
                Notice::new(Tone::Warn, f("No GPU found. {reason}", &[("reason", &hw.gpus.note.clone().unwrap_or_default())])).show(ui);
                ui.add_space(kit::GAP / 2.0);
            }
            let primary = hw.gpus.primary().map(|g| g.name.clone());
            for g in &hw.gpus.gpus {
                ui.horizontal(|ui| {
                    Text::new(g.name.clone()).role(TypeRole::BodyStrong).show(ui);
                    if Some(&g.name) == primary.as_ref() && hw.gpus.gpus.len() > 1 {
                        Badge::new(t("for models"))
                            .variant(soft(Tone::Accent))
                            .tooltip(t("The card with the most graphics memory of its own"))
                            .show(ui);
                    }
                });
                let total = g.vram_total_bytes.get().copied();
                let used = g.vram_used_bytes.get().copied();
                let (value, frac) = match (used, total) {
                    (Some(u), Some(total)) => (
                        f("{used} of {total} in use", &[("used", &human_bytes(u)), ("total", &human_bytes(total))]),
                        Some(u as f32 / total.max(1) as f32),
                    ),
                    _ => (g.vram_used_bytes.explain(|b| human_bytes(*b)), None),
                };
                kit::meter(ui, t("Graphics memory"), &value, frac);
                if let Some(&s) = g.shared_used_bytes.get()
                    && s > 0
                {
                    Text::new(f("{size} moved to system RAM", &[("size", &human_bytes(s))])).role(TypeRole::Caption).shade(Shade::Muted).show(ui);
                }
                Text::new(f("Source: {source}", &[("source", &g.source)])).role(TypeRole::Caption).shade(Shade::Faint).show(ui);
                ui.add_space(kit::GAP);
            }
            let total = hw.memory.total_bytes.get().copied();
            let avail = hw.memory.available_bytes.get().copied();
            let (value, frac) = match (avail, total) {
                (Some(a), Some(total)) => (
                    f("{free} free of {total}", &[("free", &human_bytes(a)), ("total", &human_bytes(total))]),
                    Some(1.0 - a as f32 / total.max(1) as f32),
                ),
                _ => (hw.memory.available_bytes.explain(|b| human_bytes(*b)), None),
            };
            kit::meter(ui, t("Main memory"), &value, frac);
        });
    }

    fn folders(&mut self, ui: &mut Ui) {
        let report = self.core.report.get();
        kit::card(ui, |ui| {
            card_title(ui, t("Folders"), t("Where models, chats and settings are kept"));
            match report.ready() {
                Some(r) => {
                    path_row(ui, t("Your models"), &r.models_dir);
                    for d in &r.shared_dirs {
                        path_row(ui, t("Also used"), d);
                    }
                    path_row(ui, t("Chats"), &r.chats_dir);
                    if let Some(p) = &r.settings_file {
                        path_row(ui, t("Settings"), p);
                    }
                }
                None => {
                    Spinner::new().show(ui);
                }
            }
            kit::divider(ui);
            ui.add_space(kit::GAP / 2.0);
            Text::new(t("Download models to")).role(TypeRole::Label).show(ui);
            let mut apply = false;
            ui.horizontal(|ui| {
                let w = (ui.available_width() - FIELD_BUTTON_W).max(FIELD_BUTTON_W);
                ui.allocate_ui(egui::vec2(w, ui.spacing().interact_size.y), |ui| {
                    apply |= TextField::new(t("Download models to"), Bind::bound(&mut self.models_dir))
                        .placeholder(t("empty: the shared model folder of the Craft suite"))
                        .submits()
                        .sizing(Sizing::FillWidth)
                        .show(ui)
                        .submitted;
                });
                apply |= button(ui, t("Apply"));
            });
            if apply {
                let models_dir = Some(self.models_dir.clone());
                self.set(SettingsSetArgs { models_dir, ..Default::default() });
            }
            match self.saved.get() {
                Loadable::Failed(e) => {
                    Notice::new(Tone::Bad, e).show(ui);
                }
                Loadable::Ready(report) => {
                    for p in &report.problems {
                        Notice::new(Tone::Warn, p.clone()).show(ui);
                    }
                }
                _ => {}
            }
        });
    }

    fn hugging_face(&mut self, ui: &mut Ui) {
        let report = self.core.report.get();
        kit::card(ui, |ui| {
            card_title(ui, "Hugging Face", t("Where models are downloaded from; a token opens gated repos such as Llama or Gemma"));
            let Some(report) = report.ready() else {
                Spinner::new().show(ui);
                return;
            };
            if let Some(e) = &report.huggingface_error {
                Notice::new(Tone::Warn, f("not reachable: {reason}", &[("reason", e)])).show(ui);
                ui.add_space(kit::GAP / 2.0);
            }
            let source = report.hf_token.source;
            ui.horizontal(|ui| {
                Text::new(match source {
                    TokenSource::Environment => t("token from HF_TOKEN (for gated repos)"),
                    TokenSource::Keychain => t("token from the keychain (for gated repos)"),
                    TokenSource::None => t("no Hugging Face token is set"),
                })
                .show(ui);
                if source == TokenSource::Keychain && button(ui, t("Remove token")) {
                    self.clear_token();
                }
            });
            if let Some(e) = &report.hf_token.keychain_error {
                Text::new(f("the keychain cannot be read: {reason}", &[("reason", e)])).role(TypeRole::Caption).shade(Shade::Muted).show(ui);
            }
            if source != TokenSource::Environment {
                ui.add_space(kit::GAP / 2.0);
                let has_token = !self.token.trim().is_empty();
                let mut store = false;
                ui.horizontal(|ui| {
                    let w = (ui.available_width() - FIELD_BUTTON_W).max(FIELD_BUTTON_W);
                    ui.allocate_ui(egui::vec2(w, ui.spacing().interact_size.y), |ui| {
                        store |= TextField::new(t("Hugging Face token"), Bind::bound(&mut self.token))
                            .masked()
                            .placeholder(t("Hugging Face token"))
                            .submits()
                            .sizing(Sizing::FillWidth)
                            .show(ui)
                            .submitted;
                    });
                    store |= primary_icon(ui, "lock", t("Store in keychain"), has_token);
                });
                if store && has_token {
                    self.store_token();
                }
            }
            if let Some(e) = self.token_error.get() {
                Notice::new(Tone::Bad, e).show(ui);
            }
        });
    }

    fn language(&mut self, ui: &mut Ui) {
        kit::card(ui, |ui| {
            card_title(ui, t("Language"), t("The language of the interface"));
            let mut entries = vec![Entry::new("auto".to_string(), t("like the system"))];
            entries.extend(llmc_l10n::languages().into_iter().map(|(code, name)| Entry::new(code, name)));
            let before = self.language.clone();
            Select::new(t("Language"), Bind::bound(&mut self.language), &entries).show(ui);
            if self.language != before {
                // Sofort umschalten; gespeichert wird über `settings.set`.
                llmc_l10n::set_language(&self.language);
                let language = Some(self.language.clone());
                self.set(SettingsSetArgs { language, ..Default::default() });
            }
        });
    }

    /// `settings.set`
    fn set(&mut self, args: SettingsSetArgs) {
        let core = self.core.clone();
        self.core.load(&self.saved, move |cmd| async move {
            let report = llmc_commands::settings_set(&cmd, args).await;
            // Der Modellordner kann sich geändert haben.
            core.refresh_models();
            core.refresh_health();
            report
        });
    }

    /// Legt das Token im Schlüsselbund ab. Das ist bewusst kein Befehl des Registers:
    /// Ein Token soll nicht durch die Hände eines Agenten gehen.
    fn store_token(&mut self) {
        let token = std::mem::take(&mut self.token);
        let (core, error) = (self.core.clone(), self.token_error.clone());
        self.core.rt.spawn_blocking(move || {
            error.set(secrets::set_hf_token(&token).err());
            core.refresh_health();
            core.ctx.request_repaint();
        });
    }

    /// `hub.token.clear`
    fn clear_token(&mut self) {
        let (core, error) = (self.core.clone(), self.token_error.clone());
        self.core.rt.spawn(async move {
            error.set(secrets::token_clear(&core.cmd, Default::default()).await.err().map(|e| e.message));
            core.refresh_health();
            core.ctx.request_repaint();
        });
    }
}

fn card_title(ui: &mut Ui, title: &str, subtitle: &str) {
    Text::new(title.to_string()).role(TypeRole::Heading).show(ui);
    Text::new(subtitle.to_string()).role(TypeRole::Caption).shade(Shade::Muted).show(ui);
    ui.add_space(kit::GAP);
}

fn path_row(ui: &mut Ui, label: &str, path: &str) {
    Text::new(label.to_string()).role(TypeRole::Label).show(ui);
    ui.horizontal(|ui| {
        kit::show_icon(ui, "folder");
        let w = (ui.available_width() - COPY_W).max(COPY_W);
        ui.allocate_ui_with_layout(egui::vec2(w, ui.spacing().interact_size.y), egui::Layout::left_to_right(egui::Align::Center), |ui| {
            ui.set_max_width(w);
            ui.add(egui::Label::new(egui::RichText::new(path).monospace()).selectable(true).truncate()).on_hover_text(path);
        });
        ui.push_id(path, |ui| {
            if ghost(ui, "copy", t("Copy")) {
                ui.ctx().copy_text(path.to_string());
            }
        });
    });
    ui.add_space(kit::GAP / 2.0);
}
