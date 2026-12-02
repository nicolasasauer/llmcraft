//! Chat: oben Modellwahl und Aktionen, in der Mitte der Verlauf mit
//! Denkschritten und Messwerten, unten das Eingabefeld; rechts lassen sich die
//! Einstellungen einblenden.

use crate::app::{backend_name, ghost, primary_icon, Core, Request, View};
use crate::kit::{self, Pal};
use crate::library::{display_name, short_tokens};
use crate::state::Shared;
use craft::theme::variant::Tone;
use craft::ui::buttons::Button;
use craft::ui::choice::Segmented;
use craft::ui::contract::{Bind, Entry, Props as _, Show as _, Sizing};
use craft::ui::display::{Spinner, Text};
use craft::ui::notices::Notice;
use craft::ui::pickers::Select;
use craft::ui::primitives::SubmitKey;
use craft::ui::text::TextField;
use craft::ui::value_drag::Slider;
use egui::text::LayoutJob;
use egui::{CornerRadius, FontId, Margin, TextFormat, Ui};
use futures_util::StreamExt;
use llmc_core::{ChatMessage, ChatRequest, Event, GpuMode, LoadOptions, Metrics, Phase, Role, Sampling};

#[derive(Clone, Default)]
pub(crate) struct Turn {
    pub phase: Option<(Phase, Option<String>)>,
    pub waited: u32,
    pub text: String,
    pub reasoning: String,
    pub metrics: Option<Metrics>,
    pub error: Option<String>,
    pub done: bool,
}

pub(crate) struct Msg {
    pub role: Role,
    pub text: String,
    pub reasoning: String,
    pub metrics: Option<Metrics>,
    pub error: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Think {
    Auto,
    On,
    Off,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Style {
    Precise,
    Balanced,
    Creative,
    Custom,
}

impl Style {
    fn of(t: f64) -> Style {
        match t {
            t if (t - 0.2).abs() < 1e-6 => Style::Precise,
            t if (t - 0.7).abs() < 1e-6 => Style::Balanced,
            t if (t - 1.2).abs() < 1e-6 => Style::Creative,
            _ => Style::Custom,
        }
    }
}

pub struct Workbench {
    core: Core,
    pub(crate) model: String,
    pub(crate) messages: Vec<Msg>,
    input: String,
    turn: Option<(Shared<Turn>, tokio::task::JoinHandle<()>)>,
    system_prompt: String,
    temperature: f64,
    ctx_len: u32,
    gpu: GpuMode,
    think: Think,
    pub(crate) settings_open: bool,
}

const CONTEXTS: [u32; 7] = [0, 2048, 4096, 8192, 16384, 32768, 65536];
const COLUMN_W: f32 = 780.0;
const SUGGESTIONS: [(&str, &str); 4] = [
    ("Erkläre mir etwas", "Erkläre mir in einfachen Worten, was Quantisierung bei Sprachmodellen bedeutet."),
    ("Schreibe für mich", "Schreibe eine kurze, freundliche E-Mail, mit der ich ein Treffen auf nächste Woche verschiebe."),
    ("Hilf beim Code", "Schreibe eine Rust-Funktion, die prüft, ob ein Wort ein Palindrom ist, mit Tests."),
    ("Fasse zusammen", "Fasse die wichtigsten Unterschiede zwischen RAM und VRAM in drei Stichpunkten zusammen."),
];

impl Workbench {
    pub fn new(core: Core) -> Self {
        Workbench {
            core,
            model: String::new(),
            messages: Vec::new(),
            input: String::new(),
            turn: None,
            system_prompt: String::new(),
            temperature: 0.7,
            ctx_len: 0,
            gpu: GpuMode::Auto,
            think: Think::Auto,
            settings_open: false,
        }
    }

    pub fn select_model(&mut self, full_name: String) {
        if self.model != full_name {
            self.stop();
            self.model = full_name;
            self.messages.clear();
        }
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        self.collect_finished_turn();
        let pal = Pal::of(ui);
        let full = ui.available_rect_before_wrap();
        let header_h = 60.0;
        let settings_w = if self.settings_open { 320.0 } else { 0.0 };

        let header = egui::Rect::from_min_size(full.min, egui::vec2(full.width(), header_h));
        let body = egui::Rect::from_min_max(egui::pos2(full.min.x, header.max.y), egui::pos2(full.max.x - settings_w, full.max.y));
        ui.painter().hline(header.x_range(), header.max.y - 0.5, egui::Stroke::new(1.0, pal.divider));

        let mut h = ui.new_child(egui::UiBuilder::new().max_rect(header.shrink2(egui::vec2(20.0, 12.0))).layout(egui::Layout::left_to_right(egui::Align::Center)));
        self.header(&mut h);

        if self.settings_open {
            let side = egui::Rect::from_min_max(egui::pos2(body.max.x, header.max.y), full.max);
            ui.painter().rect_filled(side, CornerRadius::ZERO, pal.chrome);
            ui.painter().vline(side.min.x + 0.5, side.y_range(), egui::Stroke::new(1.0, pal.divider));
            let mut s = ui.new_child(egui::UiBuilder::new().max_rect(side).id_salt("chat-settings"));
            s.set_clip_rect(side);
            egui::ScrollArea::vertical().id_salt("settings-scroll").auto_shrink([false, false]).show(&mut s, |ui| {
                egui::Frame::new().inner_margin(Margin::same(20)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    self.settings(ui);
                });
            });
        }

        let mut b = ui.new_child(egui::UiBuilder::new().max_rect(body).id_salt("chat-body").layout(egui::Layout::top_down(egui::Align::Min)));
        b.set_clip_rect(body);
        self.body(&mut b);
        ui.allocate_rect(full, egui::Sense::hover());
    }

    fn header(&mut self, ui: &mut Ui) {
        let models = self.core.models.get();
        match models.ready() {
            Some(list) => {
                let mut entries: Vec<Entry<String>> = vec![Entry::new(String::new(), "Modell wählen …")];
                entries.extend(list.models.iter().map(|m| Entry::new(m.full_name(), format!("{}  ·  {}", display_name(m), backend_name(m.backend)))));
                let before = self.model.clone();
                ui.allocate_ui(egui::vec2(340.0, 32.0), |ui| {
                    Select::new("Modell", Bind::bound(&mut self.model), &entries).sizing(Sizing::FillWidth).show(ui);
                });
                if self.model != before {
                    let m = std::mem::replace(&mut self.model, before);
                    self.select_model(m);
                }
                if let Some(m) = list.models.iter().find(|m| m.full_name() == self.model) {
                    ui.add_space(6.0);
                    if let Some(p) = m.parameter_size.get() {
                        kit::chip(ui, p.clone());
                    }
                    if let Some(q) = m.quantization.get() {
                        kit::chip(ui, q.clone());
                    }
                }
            }
            None => {
                Spinner::new().show(ui);
            }
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let label = if self.settings_open { "Einstellungen ausblenden" } else { "Einstellungen" };
            let b = Button::new(label).icon(kit::icon("adjustments")).variant(craft::theme::variant::Variant::GHOST).selected(self.settings_open);
            if b.show(ui).clicks > 0 {
                self.settings_open = !self.settings_open;
            }
            if !self.messages.is_empty() || self.turn.is_some() {
                if ghost(ui, "plus", "Neuer Chat") {
                    self.stop();
                    self.messages.clear();
                }
            }
        });
    }

    fn body(&mut self, ui: &mut Ui) {
        let full = ui.available_rect_before_wrap();
        if self.model.is_empty() {
            egui::ScrollArea::vertical().id_salt("chat-empty").auto_shrink([false, false]).show(ui, |ui| self.pick_model(ui));
            return;
        }

        let composer_h = 128.0;
        let list_rect = egui::Rect::from_min_max(full.min, egui::pos2(full.max.x, full.max.y - composer_h));
        let comp_rect = egui::Rect::from_min_max(egui::pos2(full.min.x, full.max.y - composer_h), full.max);

        let mut list = ui.new_child(egui::UiBuilder::new().max_rect(list_rect).id_salt("chat-list"));
        list.set_clip_rect(list_rect);
        let mut send_now: Option<String> = None;
        egui::ScrollArea::vertical().id_salt("chat").stick_to_bottom(true).auto_shrink([false, false]).show(&mut list, |ui| {
            centered(ui, |ui| {
                ui.add_space(20.0);
                if self.messages.is_empty() && self.turn.is_none() {
                    send_now = self.welcome(ui);
                }
                let name = self.model_name();
                for m in &self.messages {
                    message(ui, m.role, &name, &m.text, &m.reasoning, m.metrics.as_ref(), m.error.as_deref(), false);
                }
                if let Some((turn, _)) = &self.turn {
                    let t = turn.get();
                    live_turn(ui, &name, &t);
                }
                ui.add_space(20.0);
            });
        });

        let mut comp = ui.new_child(egui::UiBuilder::new().max_rect(comp_rect).id_salt("composer"));
        centered(&mut comp, |ui| self.composer(ui));
        if let Some(text) = send_now {
            self.input = text;
            self.send();
        }
    }

    /// Kein Modell gewählt: die vorhandenen Modelle zum Anklicken.
    fn pick_model(&mut self, ui: &mut Ui) {
        let models = self.core.models.get();
        let list = models.ready().map(|l| l.models.clone()).unwrap_or_default();
        let core = self.core.clone();
        let mut pick = None;
        centered(ui, |ui| {
            if list.is_empty() {
                kit::empty_state(
                    ui,
                    "note",
                    "Noch kein Modell zum Chatten",
                    "Lade auf „Entdecken“ ein Modell herunter oder starte Ollama bzw. LM Studio. Alles läuft lokal, nichts verlässt deinen Rechner.",
                    |ui| {
                        if primary_icon(ui, "globe", "Modelle entdecken", true) {
                            core.ask(Request::Go(View::Discover));
                        }
                    },
                );
                return;
            }
            kit::empty_state(ui, "note", "Mit welchem Modell möchtest du sprechen?", "Alles läuft lokal auf deinem Rechner – nichts verlässt ihn.", |_| {});
            ui.add_space(4.0);
            for m in list.iter().take(8) {
                let r = kit::clickable_frame(ui, false, |ui| {
                    ui.horizontal(|ui| {
                        kit::show_icon(ui, "note");
                        ui.vertical(|ui| {
                            Text::new(display_name(m)).role(craft::theme::TypeRole::BodyStrong).show(ui);
                            let mut parts = vec![backend_name(m.backend).to_string()];
                            if let Some(p) = m.parameter_size.get() {
                                parts.push(p.clone());
                            }
                            if let Some(q) = m.quantization.get() {
                                parts.push(q.clone());
                            }
                            if let Some(c) = m.context_length.get() {
                                parts.push(format!("{} Kontext", short_tokens(*c)));
                            }
                            Text::new(parts.join(" · ")).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| kit::show_icon(ui, "chevron_right"));
                    });
                });
                if r.clicked() {
                    pick = Some(m.full_name());
                }
            }
            if list.len() > 8 {
                ui.add_space(6.0);
                if ui.link(format!("Alle {} Modelle in der Bibliothek", list.len())).clicked() {
                    core.ask(Request::Go(View::Library));
                }
            }
        });
        if let Some(m) = pick {
            self.select_model(m);
        }
    }

    /// Leerer Chat: Begrüßung und Vorschläge. Liefert einen Vorschlag zum Senden.
    fn welcome(&self, ui: &mut Ui) -> Option<String> {
        let mut out = None;
        kit::empty_state(ui, "sparkles", &self.model_name(), "Stell eine Frage oder nimm einen der Vorschläge. Die Antwort entsteht auf deinem Rechner.", |_| {});
        let pal = Pal::of(ui);
        ui.columns(2, |cols| {
            for (i, (title, prompt)) in SUGGESTIONS.iter().enumerate() {
                let ui = &mut cols[i % 2];
                let r = egui::Frame::new()
                    .stroke(egui::Stroke::new(1.0, pal.border))
                    .corner_radius(CornerRadius::same(kit::RADIUS))
                    .inner_margin(Margin::same(12))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        Text::new(title.to_string()).role(craft::theme::TypeRole::BodyStrong).show(ui);
                        Text::new(prompt.to_string()).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
                    });
                let r = ui.interact(r.response.rect, ui.make_persistent_id(("suggest", i)), egui::Sense::click()).on_hover_cursor(egui::CursorIcon::PointingHand);
                if r.hovered() {
                    ui.painter().rect_stroke(r.rect, CornerRadius::same(kit::RADIUS), egui::Stroke::new(1.0, pal.accent), egui::StrokeKind::Inside);
                }
                if r.clicked() {
                    out = Some(prompt.to_string());
                }
                ui.add_space(8.0);
            }
        });
        out
    }

    fn composer(&mut self, ui: &mut Ui) {
        let pal = Pal::of(ui);
        let busy = self.turn.is_some();
        let mut send = false;
        ui.add_space(8.0);
        egui::Frame::new()
            .fill(pal.raised)
            .stroke(egui::Stroke::new(1.0, pal.border))
            .corner_radius(CornerRadius::same(14))
            .inner_margin(Margin::symmetric(12, 10))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let out = TextField::new("Nachricht", Bind::bound(&mut self.input))
                    .placeholder("Nachricht an das Modell …")
                    .lines(2)
                    .max_lines(6)
                    .wraps()
                    .submits()
                    .submit_key(SubmitKey::Enter)
                    .look(craft::ui::style::FieldLook::Quiet)
                    .sizing(Sizing::FillWidth)
                    .show(ui);
                send |= out.submitted;
                ui.horizontal(|ui| {
                    Text::new("Enter sendet · Shift+Enter für eine neue Zeile").role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Faint).show(ui);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if busy {
                            if Button::new("Stopp").icon(kit::icon("square")).show(ui).clicks > 0 {
                                self.stop();
                            }
                        } else {
                            send |= primary_icon(ui, "arrow_up", "Senden", !self.input.trim().is_empty());
                        }
                    });
                });
            });
        if send && !busy && !self.input.trim().is_empty() {
            self.send();
        }
    }

    fn settings(&mut self, ui: &mut Ui) {
        Text::new("Einstellungen").role(craft::theme::TypeRole::Title).show(ui);
        Text::new("Gelten ab der nächsten Nachricht.").role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
        ui.add_space(16.0);

        Text::new("System-Prompt").role(craft::theme::TypeRole::Label).show(ui);
        ui.add_space(4.0);
        TextField::new("System-Prompt", Bind::bound(&mut self.system_prompt))
            .lines(4)
            .wraps()
            .placeholder("z. B. „Antworte knapp und auf Deutsch.“")
            .sizing(Sizing::FillWidth)
            .show(ui);
        ui.add_space(18.0);

        Text::new("Antwortstil").role(craft::theme::TypeRole::Label).show(ui);
        ui.add_space(4.0);
        let mut style = Style::of(self.temperature);
        let styles = [Entry::new(Style::Precise, "Präzise"), Entry::new(Style::Balanced, "Ausgewogen"), Entry::new(Style::Creative, "Kreativ")];
        let before = style;
        Segmented::new("Antwortstil", Bind::bound(&mut style), &styles).show(ui);
        if style != before {
            self.temperature = match style {
                Style::Precise => 0.2,
                Style::Balanced => 0.7,
                Style::Creative => 1.2,
                Style::Custom => self.temperature,
            };
        }
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            Text::new("Temperatur").role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                Text::new(format!("{:.2}", self.temperature)).role(craft::theme::TypeRole::Caption).show(ui);
            });
        });
        Slider::new(Bind::bound(&mut self.temperature), 0.0..=2.0).sizing(Sizing::FillWidth).show(ui);
        ui.add_space(18.0);

        Text::new("Denkschritte").role(craft::theme::TypeRole::Label).show(ui);
        ui.add_space(4.0);
        let think_entries = [Entry::new(Think::Auto, "Automatisch"), Entry::new(Think::On, "An"), Entry::new(Think::Off, "Aus")];
        Segmented::new("Denkschritte", Bind::bound(&mut self.think), &think_entries).show(ui);
        ui.add_space(18.0);

        let id = ui.make_persistent_id("load-settings");
        let mut open = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(self.ctx_len != 0 || self.gpu != GpuMode::Auto);
        let b = Button::new("Laden und Hardware").icon(kit::icon(if open { "chevron_down" } else { "chevron_right" })).variant(craft::theme::variant::Variant::GHOST);
        if b.show(ui).clicks > 0 {
            open = !open;
            ui.data_mut(|d| d.insert_temp(id, open));
        }
        if open {
            ui.add_space(4.0);
            let ctx_entries: Vec<Entry<u32>> =
                CONTEXTS.iter().map(|&c| Entry::new(c, if c == 0 { "Vorgabe des Modells".to_string() } else { format!("{} Tokens", short_tokens(c as u64)) })).collect();
            Text::new("Kontextlänge").role(craft::theme::TypeRole::Label).show(ui);
            Select::new("Kontext", Bind::bound(&mut self.ctx_len), &ctx_entries).sizing(Sizing::FillWidth).show(ui);
            ui.add_space(10.0);
            let gpu_entries = [Entry::new(GpuMode::Auto, "Automatisch"), Entry::new(GpuMode::Max, "Alles auf die GPU"), Entry::new(GpuMode::Off, "Nur CPU")];
            Text::new("Grafikkarte").role(craft::theme::TypeRole::Label).show(ui);
            Select::new("GPU", Bind::bound(&mut self.gpu), &gpu_entries).sizing(Sizing::FillWidth).show(ui);
            if self.model.starts_with("lmstudio/") && (self.ctx_len != 0 || self.gpu != GpuMode::Auto) {
                ui.add_space(8.0);
                Notice::new(Tone::Warn, "LM Studio übernimmt Kontext und GPU nur beim Laden; die Anfrage wird abgelehnt.").show(ui);
            }
        }
    }

    fn model_name(&self) -> String {
        let models = self.core.models.get();
        models
            .ready()
            .and_then(|l| l.models.iter().find(|m| m.full_name() == self.model).map(display_name))
            .unwrap_or_else(|| self.model.clone())
    }

    fn collect_finished_turn(&mut self) {
        let finished = self.turn.as_ref().is_some_and(|(t, _)| t.lock().done);
        if finished {
            let (turn, _) = self.turn.take().expect("geprüft");
            let t = turn.get();
            self.messages.push(Msg { role: Role::Assistant, text: t.text, reasoning: t.reasoning, metrics: t.metrics, error: t.error });
        }
    }

    fn stop(&mut self) {
        if let Some((turn, handle)) = self.turn.take() {
            handle.abort();
            let t = turn.get();
            self.messages.push(Msg { role: Role::Assistant, text: t.text, reasoning: t.reasoning, metrics: None, error: Some("abgebrochen".into()) });
        }
    }

    fn send(&mut self) {
        let models = self.core.models.get();
        let Some(entry) = models.ready().and_then(|l| l.models.iter().find(|m| m.full_name() == self.model).cloned()) else {
            self.messages.push(Msg {
                role: Role::Assistant,
                text: String::new(),
                reasoning: String::new(),
                metrics: None,
                error: Some(format!("Modell {} nicht mehr vorhanden", self.model)),
            });
            return;
        };
        let text = std::mem::take(&mut self.input).trim().to_string();
        self.messages.push(Msg { role: Role::User, text, reasoning: String::new(), metrics: None, error: None });

        let mut history: Vec<ChatMessage> = Vec::new();
        if !self.system_prompt.trim().is_empty() {
            history.push(ChatMessage::new(Role::System, self.system_prompt.clone()));
        }
        // Nur erfolgreiche Antworten gehören in den nächsten Prompt, Denkschritte nie.
        for m in &self.messages {
            if m.error.is_none() && !m.text.is_empty() {
                history.push(ChatMessage::new(m.role, m.text.clone()));
            }
        }
        let req = ChatRequest {
            model: entry.id.clone(),
            messages: history,
            sampling: Sampling { temperature: Some(self.temperature as f32), ..Default::default() },
            load: LoadOptions { context_length: (self.ctx_len > 0).then_some(self.ctx_len), gpu: self.gpu },
            think: match self.think {
                Think::Auto => None,
                Think::On => Some(true),
                Think::Off => Some(false),
            },
        };

        let turn: Shared<Turn> = Shared::default();
        let (engine, ctx, t2) = (self.core.engine.clone(), self.core.ctx.clone(), turn.clone());
        let handle = self.core.rt.spawn(async move {
            let stream = engine.chat(&entry, req);
            futures_util::pin_mut!(stream);
            while let Some(ev) = stream.next().await {
                let mut t = t2.lock();
                match ev {
                    Event::Status { phase, note } => t.phase = Some((phase, note)),
                    Event::Heartbeat => t.waited += 10,
                    Event::Reasoning { text } => t.reasoning.push_str(&text),
                    Event::Delta { text } => t.text.push_str(&text),
                    Event::Done { metrics } => {
                        t.metrics = Some(metrics);
                        t.done = true;
                    }
                    Event::Error { message } => {
                        t.error = Some(message);
                        t.done = true;
                    }
                }
                drop(t);
                ctx.request_repaint();
            }
            let mut t = t2.lock();
            if !t.done {
                t.error.get_or_insert_with(|| "Antwortstrom endete ohne Abschluss".into());
                t.done = true;
            }
            drop(t);
            ctx.request_repaint();
        });
        self.turn = Some((turn, handle));
    }
}

/// Eine mittige Spalte mit begrenzter Breite, wie man sie von Chat-Apps kennt.
fn centered(ui: &mut Ui, add: impl FnOnce(&mut Ui)) {
    let avail = ui.available_width();
    let w = (avail - 48.0).clamp(240.0, COLUMN_W);
    let pad = ((avail - w) / 2.0).max(0.0);
    ui.horizontal_top(|ui| {
        ui.add_space(pad);
        ui.allocate_ui_with_layout(egui::vec2(w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
            ui.set_width(w);
            add(ui);
        });
    });
}

/// Die laufende Antwort: Phase, Denkschritte live, dann der Text.
fn live_turn(ui: &mut Ui, name: &str, t: &Turn) {
    if !t.text.is_empty() {
        message(ui, Role::Assistant, name, &t.text, &t.reasoning, None, None, true);
        return;
    }
    let pal = Pal::of(ui);
    assistant_head(ui, name);
    ui.horizontal(|ui| {
        ui.add_space(36.0);
        ui.vertical(|ui| {
            ui.horizontal(|ui| {
                Spinner::new().show(ui);
                let label = if !t.reasoning.is_empty() {
                    format!("denkt nach … ({} Zeichen)", t.reasoning.chars().count())
                } else {
                    let base = match &t.phase {
                        Some((p, Some(n))) => format!("{} – {n}", p.label()),
                        Some((p, None)) => p.label().to_string(),
                        None => "wartet".into(),
                    };
                    if t.waited > 0 {
                        format!("{base} ({} s)", t.waited)
                    } else {
                        base
                    }
                };
                Text::new(label).shade(craft::ui::display::Shade::Muted).show(ui);
            });
            if !t.reasoning.is_empty() {
                let tail: String = {
                    let chars: Vec<char> = t.reasoning.chars().collect();
                    chars[chars.len().saturating_sub(400)..].iter().collect()
                };
                ui.add_space(4.0);
                kit::well(ui, |ui| {
                    ui.add(egui::Label::new(egui::RichText::new(tail).color(pal.muted).size(12.5)).wrap());
                });
            }
        });
    });
    ui.add_space(14.0);
}

fn assistant_head(ui: &mut Ui, name: &str) {
    let pal = Pal::of(ui);
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(egui::vec2(28.0, 28.0), egui::Sense::hover());
        ui.painter().circle_filled(rect.center(), 14.0, pal.accent_soft);
        kit::paint_icon_in(ui, egui::Rect::from_center_size(rect.center(), egui::vec2(16.0, 16.0)), "sparkles", pal.accent_text);
        ui.add_space(4.0);
        Text::new(name.to_string()).role(craft::theme::TypeRole::Label).shade(craft::ui::display::Shade::Muted).show(ui);
    });
}

#[allow(clippy::too_many_arguments)]
fn message(ui: &mut Ui, role: Role, name: &str, text: &str, reasoning: &str, metrics: Option<&Metrics>, error: Option<&str>, live: bool) {
    let pal = Pal::of(ui);
    match role {
        Role::User | Role::System => {
            // Rechtsbündige Blase
            let max_w = ui.available_width() * 0.78;
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                egui::Frame::new()
                    .fill(pal.accent_soft)
                    .corner_radius(CornerRadius { nw: 16, ne: 16, sw: 16, se: 4 })
                    .inner_margin(Margin::symmetric(14, 10))
                    .show(ui, |ui| {
                        ui.set_max_width(max_w);
                        ui.add(egui::Label::new(egui::RichText::new(text).color(pal.text).size(14.5)).selectable(true).wrap());
                    });
            });
            ui.add_space(14.0);
        }
        Role::Assistant => {
            assistant_head(ui, name);
            ui.horizontal(|ui| {
                ui.add_space(36.0);
                ui.vertical(|ui| {
                    ui.set_width(ui.available_width());
                    if !reasoning.is_empty() {
                        let id = ui.make_persistent_id(("thoughts", reasoning.len(), text.len()));
                        let mut open = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(false);
                        let label = format!("Denkschritte · {} Zeichen", reasoning.chars().count());
                        let b = Button::new(label)
                            .icon(kit::icon(if open { "chevron_down" } else { "chevron_right" }))
                            .variant(craft::theme::variant::Variant::GHOST)
                            .size(craft::theme::ControlSize::Sm);
                        if b.show(ui).clicks > 0 {
                            open = !open;
                            ui.data_mut(|d| d.insert_temp(id, open));
                        }
                        if open {
                            kit::well(ui, |ui| {
                                ui.add(egui::Label::new(egui::RichText::new(reasoning).color(pal.muted).size(12.5)).selectable(true).wrap());
                            });
                        }
                        ui.add_space(6.0);
                    }
                    if !text.is_empty() {
                        markdown(ui, text, &pal);
                    }
                    if let Some(e) = error {
                        ui.add_space(4.0);
                        Notice::new(Tone::Bad, e.to_string()).show(ui);
                    }
                    if !live && (!text.is_empty() || metrics.is_some()) {
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            if !text.is_empty() {
                                let r = Button::new("Kopieren").icon(kit::icon("copy")).variant(craft::theme::variant::Variant::GHOST).size(craft::theme::ControlSize::Sm).show(ui);
                                if r.clicks > 0 {
                                    ui.ctx().copy_text(text.to_string());
                                }
                            }
                            if let Some(m) = metrics {
                                Text::new(metrics_line(m)).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Faint).show(ui);
                            }
                        });
                    }
                });
            });
            ui.add_space(18.0);
        }
    }
}

/// Ein schlichter Markdown-Satz: Absätze, Überschriften, Listen, Codeblöcke,
/// **fett** und `Code` im Text. Mehr brauchen Antworten selten.
fn markdown(ui: &mut Ui, text: &str, pal: &Pal) {
    let mut in_code = false;
    let mut code = String::new();
    let mut para = String::new();
    let mut after_list = false;
    let flush = |ui: &mut Ui, para: &mut String| {
        if !para.trim().is_empty() {
            inline(ui, para.trim_end(), pal, 14.5, false);
            ui.add_space(6.0);
        }
        para.clear();
    };
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            if in_code {
                code_block(ui, code.trim_end_matches('\n'), pal);
                code.clear();
                in_code = false;
            } else {
                flush(ui, &mut para);
                in_code = true;
            }
            continue;
        }
        if in_code {
            code.push_str(line);
            code.push('\n');
            continue;
        }
        if trimmed.is_empty() {
            flush(ui, &mut para);
            if after_list {
                ui.add_space(6.0);
                after_list = false;
            }
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("### ").or_else(|| trimmed.strip_prefix("## ")).or_else(|| trimmed.strip_prefix("# ")) {
            flush(ui, &mut para);
            ui.add_space(4.0);
            inline(ui, h, pal, 16.0, true);
            ui.add_space(4.0);
            continue;
        }
        let bullet = trimmed.strip_prefix("- ").or_else(|| trimmed.strip_prefix("* "));
        let numbered = trimmed.split_once(". ").filter(|(n, _)| !n.is_empty() && n.len() <= 3 && n.chars().all(|c| c.is_ascii_digit()));
        if bullet.is_some() || numbered.is_some() {
            flush(ui, &mut para);
            let indent = (line.len() - trimmed.len()) as f32 * 6.0;
            ui.horizontal_top(|ui| {
                ui.add_space(4.0 + indent);
                let mark = match numbered {
                    Some((n, _)) => format!("{n}."),
                    None => "•".to_string(),
                };
                ui.add_sized(egui::vec2(16.0, 18.0), egui::Label::new(egui::RichText::new(mark).color(pal.muted).size(14.5)));
                ui.vertical(|ui| inline(ui, bullet.or(numbered.map(|(_, r)| r)).unwrap_or(""), pal, 14.5, false));
            });
            ui.add_space(2.0);
            after_list = true;
            continue;
        }
        if after_list {
            ui.add_space(6.0);
            after_list = false;
        }
        if !para.is_empty() {
            para.push('\n');
        }
        para.push_str(line);
    }
    if in_code && !code.is_empty() {
        code_block(ui, code.trim_end_matches('\n'), pal);
    }
    flush(ui, &mut para);
}

fn inline(ui: &mut Ui, text: &str, pal: &Pal, size: f32, strong: bool) {
    let mut job = LayoutJob::default();
    let normal = TextFormat { font_id: FontId::proportional(size), color: pal.text, ..Default::default() };
    let bold = TextFormat { color: pal.text, font_id: FontId::proportional(size), ..Default::default() };
    let code = TextFormat { font_id: FontId::monospace(size - 1.5), color: pal.text, background: pal.sunken, ..Default::default() };
    let semibold = ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("semibold".into())));
    let mut rest = text;
    let mut is_bold = strong;
    while !rest.is_empty() {
        let next_bold = rest.find("**");
        let next_code = rest.find('`');
        match (next_bold, next_code) {
            (Some(b), c) if c.is_none_or(|c| b < c) => {
                job.append(&rest[..b], 0.0, if is_bold { bold_of(&bold, semibold) } else { normal.clone() });
                is_bold = !is_bold;
                rest = &rest[b + 2..];
            }
            (_, Some(c)) => {
                job.append(&rest[..c], 0.0, if is_bold { bold_of(&bold, semibold) } else { normal.clone() });
                let after = &rest[c + 1..];
                match after.find('`') {
                    Some(end) => {
                        job.append(&after[..end], 0.0, code.clone());
                        rest = &after[end + 1..];
                    }
                    None => {
                        job.append(&rest[c..], 0.0, normal.clone());
                        rest = "";
                    }
                }
            }
            _ => {
                job.append(rest, 0.0, if is_bold { bold_of(&bold, semibold) } else { normal.clone() });
                rest = "";
            }
        }
    }
    job.wrap.max_width = ui.available_width();
    ui.add(egui::Label::new(job).selectable(true).wrap());
}

/// Fett in der halbfetten Schrift der Suite, falls geladen.
fn bold_of(f: &TextFormat, semibold: bool) -> TextFormat {
    let mut f = f.clone();
    if semibold {
        f.font_id.family = egui::FontFamily::Name("semibold".into());
    }
    f
}

fn code_block(ui: &mut Ui, code: &str, pal: &Pal) {
    egui::Frame::new().fill(pal.sunken).corner_radius(CornerRadius::same(8)).inner_margin(Margin::symmetric(12, 10)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                let r = Button::new("Kopieren").icon(kit::icon("copy")).variant(craft::theme::variant::Variant::GHOST).size(craft::theme::ControlSize::Sm).show(ui);
                if r.clicks > 0 {
                    ui.ctx().copy_text(code.to_string());
                }
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Min), |ui| {
                    egui::ScrollArea::horizontal().id_salt(ui.next_auto_id()).show(ui, |ui| {
                        ui.add(egui::Label::new(egui::RichText::new(code).font(FontId::monospace(13.0)).color(pal.text)).selectable(true).extend());
                    });
                });
            });
        });
    });
    ui.add_space(8.0);
}

fn metrics_line(m: &Metrics) -> String {
    let mut parts = Vec::new();
    if let Some(t) = m.tokens_per_second.get() {
        parts.push(format!("{t:.1} Tokens/s"));
    }
    if let Some(n) = m.completion_tokens.get() {
        parts.push(format!("{n} Tokens"));
    }
    if let Some(t) = m.time_to_first_token_ms.get() {
        parts.push(format!("erstes Token nach {:.1} s", t / 1000.0));
    }
    if let Some(t) = m.load_ms.get().filter(|t| **t >= 100.0) {
        parts.push(format!("Laden {:.1} s", t / 1000.0));
    }
    if let Some(t) = m.total_ms.get() {
        parts.push(format!("gesamt {:.1} s", t / 1000.0));
    }
    parts.join(" · ").replace('.', ",").replace("Tokens,s", "Tokens/s")
}
