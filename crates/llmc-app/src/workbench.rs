//! Chat: oben Modellwahl und Aktionen, in der Mitte der Verlauf mit
//! Denkschritten und Messwerten, unten das Eingabefeld; rechts lassen sich die
//! Einstellungen oder die gespeicherten Chats einblenden.
//!
//! Der Chat-Speicher ist die Wahrheit: `chat.send` speichert die Frage, bevor
//! das Modell läuft, und die Antwort, während sie entsteht. Die Ansicht zeigt
//! den gespeicherten Chat und darüber nur, was gerade live dazukommt.

use crate::app::{Core, Request, View, backend_name, ghost, primary_icon, soft};
use crate::kit::{self, Pal};
use crate::library::{display_name, short_tokens};
use crate::state::{Loadable, Shared};
use craft::theme::variant::Tone;
use craft::ui::buttons::Button;
use craft::ui::choice::Segmented;
use craft::ui::contract::{Bind, Entry, Props as _, Show as _, Sizing};
use craft::ui::display::{Badge, Spinner, Text};
use craft::ui::notices::Notice;
use craft::ui::pickers::Select;
use craft::ui::primitives::SubmitKey;
use craft::ui::text::TextField;
use craft::ui::value_drag::Slider;
use egui::text::LayoutJob;
use egui::{CornerRadius, FontId, Margin, TextFormat, Ui};
use llmc_commands::{
    CancellationToken, Chat, ChatArgs, ChatIdArgs, ChatSummary, ChatsListArgs, Compute, LoadPlan, MessageState, NEW_CHAT, OptimizeArgs, Optimized,
    PlanArgs, PlanNote, Progress, Think,
};
use llmc_core::human_bytes;
use llmc_core::{Event, GpuMode, Metrics, Phase, Role};
use llmc_hw::Verdict;
use llmc_l10n::{f, t};

/// Was von einer laufenden Antwort schon da ist.
#[derive(Clone, Default)]
pub(crate) struct Turn {
    pub phase: Option<(Phase, Option<String>)>,
    pub waited: u32,
    pub text: String,
    pub reasoning: String,
    /// Der gespeicherte Chat, sobald die Frage gespeichert ist.
    pub chat: Option<String>,
    /// Gesetzt, wenn der Befehl zu Ende ist: sein Fehler, falls er einen hatte.
    pub done: Option<Option<String>>,
}

/// Eine Nachricht, wie die Ansicht sie zeigt.
#[derive(Clone)]
pub(crate) struct Msg {
    pub role: Role,
    pub text: String,
    pub reasoning: String,
    pub metrics: Option<Metrics>,
    pub error: Option<String>,
    /// Die Antwort brach ab, bevor sie fertig war.
    pub interrupted: bool,
}

impl Msg {
    pub fn user(text: impl Into<String>) -> Msg {
        Msg { role: Role::User, text: text.into(), reasoning: String::new(), metrics: None, error: None, interrupted: false }
    }
}

struct Running {
    live: Shared<Turn>,
    cancel: CancellationToken,
    question: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Style {
    Precise,
    Balanced,
    Creative,
    Custom,
}

/// Die Temperaturen der drei Antwortstile.
const PRECISE: f64 = 0.2;
const BALANCED: f64 = 0.7;
const CREATIVE: f64 = 1.2;

impl Style {
    fn of(temperature: f64) -> Style {
        let near = |v: f64| (temperature - v).abs() < 1e-6;
        if near(PRECISE) {
            Style::Precise
        } else if near(BALANCED) {
            Style::Balanced
        } else if near(CREATIVE) {
            Style::Creative
        } else {
            Style::Custom
        }
    }
}

/// Was rechts neben dem Chat eingeblendet ist.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Side {
    #[default]
    None,
    Settings,
    History,
}

pub struct Workbench {
    core: Core,
    pub(crate) model: String,
    pub(crate) messages: Vec<Msg>,
    /// Der offene gespeicherte Chat; `None` ist ein neuer, noch leerer Chat.
    chat: Option<String>,
    chats: Shared<Loadable<Vec<ChatSummary>>>,
    input: String,
    turn: Option<Running>,
    /// Ein Fehler, der zu keiner gespeicherten Nachricht gehört.
    notice: Option<String>,
    system_prompt: String,
    temperature: f64,
    ctx_len: u32,
    gpu: GpuMode,
    think: Think,
    pub(crate) side: Side,
    /// Was das gewählte Modell mit den gewählten Einstellungen braucht (`model.plan`).
    plan: Shared<Loadable<LoadPlan>>,
    /// Für welche Wahl `plan` gilt: Modell, Kontext, GPU.
    planned_for: Option<(String, u32, GpuMode)>,
    /// Das Ergebnis von „Optimieren“, bis es übernommen ist (`model.optimize`).
    optimized: Shared<Loadable<Optimized>>,
    /// Was die letzte Optimierung geändert hat, zum Anzeigen.
    optimize_summary: Option<String>,
}

/// Kontextlängen zur Auswahl, in Tokens; 0 überlässt sie dem Modell.
const CONTEXTS: [u32; 7] = [0, 2048, 4096, 8192, 16384, 32768, 65536];
/// Breite der Spalte, in der der Verlauf steht.
const COLUMN_W: f32 = 780.0;
/// Höhe der Kopfzeile mit Modellwahl und Aktionen.
const HEADER_H: f32 = 60.0;
/// Breite der eingeblendeten Seitenfläche.
const SIDE_W: f32 = 320.0;
/// Höhe des Bereichs für das Eingabefeld.
const COMPOSER_H: f32 = 128.0;
/// Wie viele Zeichen vom Ende der Denkschritte live gezeigt werden.
const REASONING_TAIL: usize = 400;
/// Sekunden zwischen zwei Lebenszeichen der Engine.
const HEARTBEAT_SECONDS: u32 = 10;
/// Wie viele Modelle die Auswahl ohne gewähltes Modell höchstens zeigt.
const PICK_LIMIT: usize = 8;
/// Vorschläge für einen leeren Chat: Titel und Frage (englisch, übersetzt über `llmc-l10n`).
const SUGGESTIONS: [(&str, &str); 4] = [
    ("Explain something", "Explain in simple words what quantization means for language models."),
    ("Write for me", "Write a short, friendly email that moves a meeting to next week."),
    ("Help with code", "Write a Rust function that checks whether a word is a palindrome, with tests."),
    ("Summarize", "Summarize the most important differences between RAM and VRAM in three bullet points."),
];

impl Workbench {
    pub fn new(core: Core) -> Self {
        let prefs = core.cmd.settings.get().chat;
        let wb = Workbench {
            core,
            model: prefs.model,
            messages: Vec::new(),
            chat: None,
            chats: Shared::default(),
            input: String::new(),
            turn: None,
            notice: None,
            system_prompt: prefs.system_prompt,
            temperature: prefs.temperature,
            ctx_len: prefs.context_length,
            gpu: prefs.gpu,
            think: prefs.think,
            side: Side::None,
            plan: Shared::default(),
            planned_for: None,
            optimized: Shared::default(),
            optimize_summary: None,
        };
        wb.refresh_chats();
        wb
    }

    /// `chats.list`
    fn refresh_chats(&self) {
        if self.core.demo {
            return;
        }
        self.core.load(&self.chats, |cmd| async move { llmc_commands::chats_list(&cmd, ChatsListArgs::default()).await });
    }

    pub fn select_model(&mut self, full_name: String) {
        if self.model != full_name {
            self.model = full_name;
            self.new_chat();
        }
    }

    fn new_chat(&mut self) {
        self.stop();
        self.turn = None;
        self.chat = None;
        self.messages.clear();
        self.notice = None;
    }

    fn show(&mut self, chat: Chat) {
        self.model.clone_from(&chat.model);
        self.messages = chat
            .messages
            .into_iter()
            .map(|m| Msg {
                role: m.role,
                text: m.text,
                reasoning: m.reasoning,
                metrics: m.metrics,
                error: m.error,
                interrupted: m.state != MessageState::Complete,
            })
            .collect();
        self.chat = Some(chat.id);
    }

    /// `chats.get`
    fn open_chat(&mut self, id: &str) {
        match self.core.rt.block_on(llmc_commands::chats_get(&self.core.cmd, ChatIdArgs { id: id.to_string() })) {
            Ok(chat) => {
                self.notice = None;
                self.show(chat);
            }
            Err(e) => self.notice = Some(e.message),
        }
    }

    /// `chats.delete`
    fn delete_chat(&mut self, id: &str) {
        if self.chat.as_deref() == Some(id) {
            self.new_chat();
        }
        match self.core.rt.block_on(llmc_commands::chats_delete(&self.core.cmd, ChatIdArgs { id: id.to_string() })) {
            Ok(_) => self.refresh_chats(),
            Err(e) => self.notice = Some(e.message),
        }
    }

    /// Rechnet die Vorschau neu, wenn sich Modell, Kontext oder GPU geändert haben (`model.plan`).
    fn refresh_plan(&mut self) {
        if self.core.demo || self.model.is_empty() {
            return;
        }
        let key = (self.model.clone(), self.ctx_len, self.gpu);
        if self.planned_for.as_ref() == Some(&key) {
            return;
        }
        self.planned_for = Some(key);
        let args = PlanArgs { model: self.model.clone(), context_length: (self.ctx_len > 0).then_some(self.ctx_len), gpu: self.gpu };
        self.core.load(&self.plan, move |cmd| async move { llmc_commands::plan(&cmd, args).await });
    }

    /// `model.optimize`: die beste Einstellung für diesen Rechner ermitteln.
    fn optimize(&mut self) {
        let model = self.model.clone();
        self.optimize_summary = None;
        self.core.load(&self.optimized, move |cmd| async move { llmc_commands::optimize(&cmd, OptimizeArgs { model }).await });
    }

    /// Übernimmt ein fertiges Ergebnis von „Optimieren“ in die Einstellungen.
    fn apply_optimized(&mut self) {
        let result = match &*self.optimized.lock() {
            Loadable::Ready(o) => Ok(o.clone()),
            Loadable::Failed(e) => Err(e.clone()),
            _ => return,
        };
        self.optimized.set(Loadable::Idle);
        match result {
            Ok(o) => {
                let mut parts = Vec::new();
                if o.backend_changed {
                    parts.push(t("Switched to the backend that runs this file on the graphics card.").to_string());
                }
                // Dieselbe Datei über ein anderes Backend: der Chat bleibt offen.
                self.model = o.model;
                self.ctx_len = o.context_length.unwrap_or(0);
                self.gpu = o.gpu;
                parts.push(match o.context_length {
                    Some(c) => f("Context set to {n} tokens.", &[("n", &short_tokens(c as u64))]),
                    None => t("The context is left to the backend.").to_string(),
                });
                parts.push(
                    match (o.plan.compute, o.gpu) {
                        (Compute::Gpu, GpuMode::Max) => t("The whole model runs on the graphics card."),
                        (Compute::Gpu, _) => t("As much of the model as fits runs on the graphics card, the rest on the CPU."),
                        (Compute::Cpu, _) => t("The model runs on the CPU."),
                    }
                    .to_string(),
                );
                self.optimize_summary = Some(parts.join(" "));
            }
            Err(e) => self.optimize_summary = Some(e),
        }
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        self.collect_finished_turn();
        self.apply_optimized();
        self.refresh_plan();
        let pal = Pal::of(ui);
        let full = ui.available_rect_before_wrap();
        let side_w = if self.side == Side::None { 0.0 } else { SIDE_W };

        let header = egui::Rect::from_min_size(full.min, egui::vec2(full.width(), HEADER_H));
        let body = egui::Rect::from_min_max(egui::pos2(full.min.x, header.max.y), egui::pos2(full.max.x - side_w, full.max.y));
        ui.painter().hline(header.x_range(), header.max.y - 0.5, egui::Stroke::new(1.0, pal.divider));

        let inset = egui::vec2(kit::PAGE_PAD as f32, kit::GAP);
        let mut h = ui.new_child(egui::UiBuilder::new().max_rect(header.shrink2(inset)).layout(egui::Layout::left_to_right(egui::Align::Center)));
        self.header(&mut h);

        if self.side != Side::None {
            let side = egui::Rect::from_min_max(egui::pos2(body.max.x, header.max.y), full.max);
            ui.painter().rect_filled(side, CornerRadius::ZERO, pal.chrome);
            ui.painter().vline(side.min.x + 0.5, side.y_range(), egui::Stroke::new(1.0, pal.divider));
            let mut s = ui.new_child(egui::UiBuilder::new().max_rect(side).id_salt("chat-side"));
            s.set_clip_rect(side);
            egui::ScrollArea::vertical().id_salt("side-scroll").auto_shrink([false, false]).show(&mut s, |ui| {
                egui::Frame::new().inner_margin(Margin::same(kit::PAGE_PAD)).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    match self.side {
                        Side::History => self.history(ui),
                        _ => self.settings(ui),
                    }
                });
            });
        }

        let mut b = ui.new_child(egui::UiBuilder::new().max_rect(body).id_salt("chat-body").layout(egui::Layout::top_down(egui::Align::Min)));
        b.set_clip_rect(body);
        self.body(&mut b);
        ui.allocate_rect(full, egui::Sense::hover());
        self.remember_settings();
    }

    fn header(&mut self, ui: &mut Ui) {
        let models = self.core.models.get();
        match models.ready() {
            Some(list) => {
                let mut entries: Vec<Entry<String>> = vec![Entry::new(String::new(), t("Choose a model…"))];
                entries.extend(list.models.iter().map(|m| Entry::new(m.full_name(), format!("{}  ·  {}", display_name(m), backend_name(m.backend)))));
                // Das Modell eines gespeicherten Chats kann inzwischen fehlen; die Auswahl zeigt es trotzdem.
                if !self.model.is_empty() && !list.models.iter().any(|m| m.full_name() == self.model) {
                    entries.push(Entry::new(self.model.clone(), f("{model} (not installed)", &[("model", &self.model)])));
                }
                let before = self.model.clone();
                ui.allocate_ui(egui::vec2(SIDE_W, ui.spacing().interact_size.y), |ui| {
                    Select::new(t("Model"), Bind::bound(&mut self.model), &entries).sizing(Sizing::FillWidth).show(ui);
                });
                if self.model != before {
                    let m = std::mem::replace(&mut self.model, before);
                    self.select_model(m);
                }
                if let Some(m) = list.models.iter().find(|m| m.full_name() == self.model) {
                    ui.add_space(kit::GAP / 2.0);
                    if let Some(p) = m.parameter_size.get() {
                        kit::chip(ui, p.clone());
                    }
                    if let Some(q) = m.quantization.get() {
                        kit::chip(ui, q.clone());
                    }
                }
                // Die Ampel für die gewählten Einstellungen, schon vor der ersten Nachricht.
                if let Some(p) = self.plan.lock().ready()
                    && p.model == self.model
                {
                    Badge::new(t(p.report.verdict.label())).variant(soft(verdict_tone(p.report.verdict))).tooltip(plan_line(p)).show(ui);
                }
            }
            None => {
                Spinner::new().show(ui);
            }
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let settings = Button::new(t("Settings"))
                .icon(kit::icon("adjustments"))
                .variant(craft::theme::variant::Variant::GHOST)
                .selected(self.side == Side::Settings);
            if settings.show(ui).clicks > 0 {
                self.side = if self.side == Side::Settings { Side::None } else { Side::Settings };
            }
            let history =
                Button::new(t("Chats")).icon(kit::icon("clock")).variant(craft::theme::variant::Variant::GHOST).selected(self.side == Side::History);
            if history.show(ui).clicks > 0 {
                self.side = if self.side == Side::History { Side::None } else { Side::History };
                self.refresh_chats();
            }
            if (!self.messages.is_empty() || self.turn.is_some()) && ghost(ui, "plus", t("New chat")) {
                self.new_chat();
            }
        });
    }

    /// Die gespeicherten Chats, der zuletzt geänderte zuerst.
    fn history(&mut self, ui: &mut Ui) {
        Text::new(t("Chats")).role(craft::theme::TypeRole::Title).show(ui);
        Text::new(t("Every chat is stored on this computer.")).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
        ui.add_space(kit::GAP);
        let mut open: Option<String> = None;
        let mut delete: Option<String> = None;
        match self.chats.get() {
            Loadable::Idle | Loadable::Loading => {
                Spinner::new().show(ui);
            }
            Loadable::Failed(e) => {
                Notice::new(Tone::Bad, e).show(ui);
            }
            Loadable::Ready(list) => {
                if list.is_empty() {
                    Text::new(t("Chats appear here once you send a message.")).shade(craft::ui::display::Shade::Muted).show(ui);
                }
                for c in &list {
                    let is_open = self.chat.as_deref() == Some(c.id.as_str());
                    ui.push_id(&c.id, |ui| {
                        let r = kit::clickable_frame(ui, is_open, |ui| {
                            let title = if c.title.is_empty() { t("Untitled chat").to_string() } else { c.title.clone() };
                            Text::new(kit::ellipsize_middle(&title, 40)).role(craft::theme::TypeRole::BodyStrong).show(ui);
                            let model = c.model.rsplit('/').next().unwrap_or(&c.model);
                            Text::new(kit::ellipsize_middle(model, 40))
                                .role(craft::theme::TypeRole::Caption)
                                .shade(craft::ui::display::Shade::Muted)
                                .show(ui);
                        });
                        if r.clicked() {
                            open = Some(c.id.clone());
                        }
                        if is_open && ghost(ui, "trash", t("Delete this chat")) {
                            delete = Some(c.id.clone());
                        }
                    });
                }
            }
        }
        if let Some(id) = open {
            self.stop();
            self.turn = None;
            self.open_chat(&id);
        }
        if let Some(id) = delete {
            self.delete_chat(&id);
        }
    }

    fn body(&mut self, ui: &mut Ui) {
        let full = ui.available_rect_before_wrap();
        if self.model.is_empty() {
            egui::ScrollArea::vertical().id_salt("chat-empty").auto_shrink([false, false]).show(ui, |ui| self.pick_model(ui));
            return;
        }

        let list_rect = egui::Rect::from_min_max(full.min, egui::pos2(full.max.x, full.max.y - COMPOSER_H));
        let comp_rect = egui::Rect::from_min_max(egui::pos2(full.min.x, full.max.y - COMPOSER_H), full.max);

        let mut list = ui.new_child(egui::UiBuilder::new().max_rect(list_rect).id_salt("chat-list"));
        list.set_clip_rect(list_rect);
        let mut send_now: Option<String> = None;
        egui::ScrollArea::vertical().id_salt("chat").stick_to_bottom(true).auto_shrink([false, false]).show(&mut list, |ui| {
            centered(ui, |ui| {
                ui.add_space(kit::PAGE_PAD as f32);
                if self.messages.is_empty() && self.turn.is_none() {
                    send_now = self.welcome(ui);
                }
                let name = self.model_name();
                let count = self.messages.len();
                for (i, m) in self.messages.iter().enumerate() {
                    let offer_again = i + 1 == count && self.turn.is_none();
                    if ui.push_id(i, |ui| message(ui, &name, m, false, offer_again)).inner {
                        send_now = self.messages.iter().rev().find(|m| m.role == Role::User).map(|m| m.text.clone());
                    }
                }
                if let Some(turn) = &self.turn {
                    message(ui, &name, &Msg::user(turn.question.clone()), false, false);
                    live_turn(ui, &name, &turn.live.get());
                }
                if let Some(n) = &self.notice {
                    Notice::new(Tone::Bad, n.clone()).show(ui);
                }
                ui.add_space(kit::PAGE_PAD as f32);
            });
        });

        let mut comp = ui.new_child(egui::UiBuilder::new().max_rect(comp_rect).id_salt("composer"));
        centered(&mut comp, |ui| self.composer(ui));
        if let Some(text) = send_now
            && self.turn.is_none()
        {
            self.send(text);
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
                    t("No model to chat with yet"),
                    t("Download a model under “Discover”, or start Ollama or LM Studio. Everything runs locally; nothing leaves your computer."),
                    |ui| {
                        if primary_icon(ui, "globe", t("Discover models"), true) {
                            core.ask(Request::Go(View::Discover));
                        }
                    },
                );
                return;
            }
            kit::empty_state(
                ui,
                "note",
                t("Which model would you like to talk to?"),
                t("Everything runs locally on your computer – nothing leaves it."),
                |_| {},
            );
            for m in list.iter().take(PICK_LIMIT) {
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
                                parts.push(f("{n} context", &[("n", &short_tokens(*c))]));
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
            if list.len() > PICK_LIMIT {
                ui.add_space(kit::GAP / 2.0);
                if ui.link(f("All {n} models in the library", &[("n", &list.len().to_string())])).clicked() {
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
        kit::empty_state(
            ui,
            "sparkles",
            &self.model_name(),
            t("Ask a question or take one of the suggestions. The answer is made on your computer."),
            |_| {},
        );
        let pal = Pal::of(ui);
        ui.columns(2, |cols| {
            for (i, (title, prompt)) in SUGGESTIONS.iter().enumerate() {
                let Some(ui) = cols.get_mut(i % 2) else { continue };
                let r = egui::Frame::new()
                    .stroke(egui::Stroke::new(1.0, pal.border))
                    .corner_radius(CornerRadius::same(kit::RADIUS))
                    .inner_margin(Margin::same(kit::GAP as i8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        Text::new(t(title)).role(craft::theme::TypeRole::BodyStrong).show(ui);
                        Text::new(t(prompt)).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
                    });
                let r = ui
                    .interact(r.response.rect, ui.make_persistent_id(("suggest", i)), egui::Sense::click())
                    .on_hover_cursor(egui::CursorIcon::PointingHand);
                if r.hovered() {
                    ui.painter().rect_stroke(r.rect, CornerRadius::same(kit::RADIUS), egui::Stroke::new(1.0, pal.accent), egui::StrokeKind::Inside);
                }
                if r.clicked() {
                    out = Some(t(prompt).to_string());
                }
                ui.add_space(kit::GAP / 2.0);
            }
        });
        out
    }

    fn composer(&mut self, ui: &mut Ui) {
        let pal = Pal::of(ui);
        let busy = self.turn.is_some();
        let mut send = false;
        let mut stop = false;
        ui.add_space(kit::GAP / 2.0);
        egui::Frame::new()
            .fill(pal.raised)
            .stroke(egui::Stroke::new(1.0, pal.border))
            .corner_radius(CornerRadius::same(kit::RADIUS))
            .inner_margin(Margin::same(kit::GAP as i8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                let out = TextField::new(t("Message"), Bind::bound(&mut self.input))
                    .placeholder(t("Message to the model…"))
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
                    Text::new(t("Enter sends · Shift+Enter starts a new line"))
                        .role(craft::theme::TypeRole::Caption)
                        .shade(craft::ui::display::Shade::Faint)
                        .show(ui);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if busy {
                            stop = Button::new(t("Stop")).icon(kit::icon("square")).show(ui).clicks > 0;
                        } else {
                            send |= primary_icon(ui, "arrow_up", t("Send"), !self.input.trim().is_empty());
                        }
                    });
                });
            });
        if stop {
            self.stop();
        }
        if send && !busy && !self.input.trim().is_empty() {
            let text = std::mem::take(&mut self.input).trim().to_string();
            self.send(text);
        }
    }

    /// Was die gewählten Einstellungen mit diesem Modell brauchen, und der Knopf, der sie optimiert.
    fn resources(&mut self, ui: &mut Ui) {
        if self.model.is_empty() {
            return;
        }
        let plan = self.plan.get();
        let busy = self.optimized.lock().is_loading();
        let mut go = false;
        kit::card(ui, |ui| {
            Text::new(t("Resource use")).role(craft::theme::TypeRole::Heading).show(ui);
            help(ui, t("What this model needs with the settings below, estimated before it is loaded."));
            ui.add_space(kit::GAP / 2.0);
            match &plan {
                Loadable::Ready(p) => {
                    let rep = &p.report;
                    let (label, free) = match p.compute {
                        Compute::Gpu => (t("Graphics memory"), p.free_bytes()),
                        Compute::Cpu => (t("Main memory"), p.free_bytes()),
                    };
                    let (value, frac) = match (rep.total_bytes.get(), free.get()) {
                        (Some(&need), Some(&free)) => (
                            f("{need} of {free} free", &[("need", &human_bytes(need)), ("free", &human_bytes(free))]),
                            Some(need as f32 / free.max(1) as f32),
                        ),
                        _ => (rep.total_bytes.show(|b| human_bytes(*b)), None),
                    };
                    kit::meter(ui, label, &value, frac);
                    ui.add_space(kit::GAP / 2.0);
                    ui.horizontal_wrapped(|ui| {
                        Badge::new(t(rep.verdict.label())).variant(soft(verdict_tone(rep.verdict))).show(ui);
                        kit::chip(
                            ui,
                            match p.compute {
                                Compute::Gpu => t("runs on the graphics card"),
                                Compute::Cpu => t("runs on the CPU"),
                            },
                        );
                    });
                    ui.add_space(kit::GAP / 2.0);
                    part(ui, t("Model weights"), human_bytes(rep.weights_bytes));
                    part(ui, t("Memory for the context"), rep.kv_cache_bytes.show(|b| human_bytes(*b)));
                    part(ui, t("Working buffers"), rep.overhead_bytes.show(|b| human_bytes(*b)));
                    if let Some(reason) = &rep.reason {
                        help(ui, reason);
                    }
                    for n in &p.notes {
                        help(ui, note_text(*n));
                    }
                }
                Loadable::Failed(e) => {
                    Notice::new(Tone::Warn, e.clone()).show(ui);
                }
                _ => {
                    Spinner::new().show(ui);
                }
            }
            ui.add_space(kit::GAP);
            go = primary_icon(ui, "wand", t("Optimize for this computer"), !busy);
            help(
                ui,
                t("Picks the settings that use your hardware best: the graphics card wherever possible, and the longest context that still fits."),
            );
            if let Some(summary) = &self.optimize_summary {
                ui.add_space(kit::GAP / 2.0);
                Notice::new(Tone::Info, summary.clone()).show(ui);
            }
        });
        if go {
            self.optimize();
        }
    }

    fn settings(&mut self, ui: &mut Ui) {
        Text::new(t("Settings")).role(craft::theme::TypeRole::Title).show(ui);
        Text::new(t("They apply from the next message on.")).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
        ui.add_space(kit::GAP);
        self.resources(ui);
        ui.add_space(kit::GAP * 1.5);

        Text::new(t("System prompt")).role(craft::theme::TypeRole::Label).show(ui);
        TextField::new(t("System prompt"), Bind::bound(&mut self.system_prompt))
            .lines(4)
            .wraps()
            .placeholder(t("e.g. “Answer briefly.”"))
            .sizing(Sizing::FillWidth)
            .show(ui);
        help(
            ui,
            t(
                "A standing instruction the model follows in every answer: its role, tone or language. Leave it empty for the model's normal behaviour.",
            ),
        );
        ui.add_space(kit::GAP * 1.5);

        Text::new(t("Answer style")).role(craft::theme::TypeRole::Label).show(ui);
        let mut style = Style::of(self.temperature);
        let styles =
            [Entry::new(Style::Precise, t("Precise")), Entry::new(Style::Balanced, t("Balanced")), Entry::new(Style::Creative, t("Creative"))];
        let before = style;
        Segmented::new(t("Answer style"), Bind::bound(&mut style), &styles).show(ui);
        if style != before {
            self.temperature = match style {
                Style::Precise => PRECISE,
                Style::Balanced => BALANCED,
                Style::Creative => CREATIVE,
                Style::Custom => self.temperature,
            };
        }
        help(
            ui,
            t(
                "Precise suits facts and code: the model picks the most likely words. Creative suits ideas and stories: answers vary more and can stray.",
            ),
        );
        ui.add_space(kit::GAP / 2.0);
        ui.horizontal(|ui| {
            Text::new(t("Temperature")).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                Text::new(kit::decimal(self.temperature, 2)).role(craft::theme::TypeRole::Caption).show(ui);
            });
        });
        Slider::new(Bind::bound(&mut self.temperature), 0.0..=2.0).sizing(Sizing::FillWidth).show(ui);
        help(
            ui,
            t(
                "The number behind the answer style: 0 always gives the same answer, higher values make it more varied. It does not change memory use or speed.",
            ),
        );
        ui.add_space(kit::GAP * 1.5);

        Text::new(t("Reasoning")).role(craft::theme::TypeRole::Label).show(ui);
        let think_entries = [Entry::new(Think::Auto, t("Automatic")), Entry::new(Think::On, t("On")), Entry::new(Think::Off, t("Off"))];
        Segmented::new(t("Reasoning"), Bind::bound(&mut self.think), &think_entries).show(ui);
        help(
            ui,
            t(
                "Some models think step by step before they answer. That often makes answers better and always makes them slower. Off answers at once; only models that can reason react to this.",
            ),
        );
        ui.add_space(kit::GAP * 1.5);

        Text::new(t("Context length")).role(craft::theme::TypeRole::Label).show(ui);
        let ctx_entries: Vec<Entry<u32>> = CONTEXTS
            .iter()
            .map(|&c| Entry::new(c, if c == 0 { t("Default (usually 8K)").to_string() } else { f("{n} tokens", &[("n", &short_tokens(c as u64))]) }))
            .collect();
        // Ein optimierter Wert außerhalb der Liste (ein Modell mit kurzem Kontext) bleibt wählbar.
        let mut ctx_entries = ctx_entries;
        if !CONTEXTS.contains(&self.ctx_len) {
            ctx_entries.push(Entry::new(self.ctx_len, f("{n} tokens", &[("n", &self.ctx_len.to_string())])));
        }
        Select::new(t("Context"), Bind::bound(&mut self.ctx_len), &ctx_entries).sizing(Sizing::FillWidth).show(ui);
        help(
            ui,
            t(
                "How much text the model can keep in view at once: the chat so far plus its answer. A token is about three quarters of a word. Longer needs more memory and makes long chats slower; the model reloads when you change it.",
            ),
        );
        ui.add_space(kit::GAP * 1.5);

        Text::new(t("Graphics card")).role(craft::theme::TypeRole::Label).show(ui);
        let gpu_entries = [
            Entry::new(GpuMode::Auto, t("Automatic")),
            Entry::new(GpuMode::Max, t("Everything on the GPU")),
            Entry::new(GpuMode::Off, t("CPU only")),
        ];
        Select::new(t("GPU"), Bind::bound(&mut self.gpu), &gpu_entries).sizing(Sizing::FillWidth).show(ui);
        help(
            ui,
            t(
                "The graphics card computes answers many times faster than the CPU. Automatic lets the backend decide how much of the model goes there. Everything on the GPU is fastest when the model fits into graphics memory. CPU only keeps the graphics card free for other programs.",
            ),
        );
        if self.model.starts_with("lmstudio/") && (self.ctx_len != 0 || self.gpu != GpuMode::Auto) {
            ui.add_space(kit::GAP / 2.0);
            Notice::new(Tone::Warn, t("LM Studio takes context and GPU only when it loads a model; the request will be refused.")).show(ui);
        }
    }

    fn model_name(&self) -> String {
        let models = self.core.models.get();
        models.ready().and_then(|l| l.models.iter().find(|m| m.full_name() == self.model).map(display_name)).unwrap_or_else(|| self.model.clone())
    }

    /// Merkt sich Modell und Einstellungen. Geschrieben wird erst, wenn sich etwas
    /// geändert hat und zur Ruhe gekommen ist.
    fn remember_settings(&self) {
        if self.core.demo {
            return;
        }
        let saved = self.core.cmd.settings.get().chat;
        let changed = saved.model != self.model
            || saved.system_prompt != self.system_prompt
            || saved.temperature != self.temperature
            || saved.context_length != self.ctx_len
            || saved.gpu != self.gpu
            || saved.think != self.think;
        if changed {
            self.core.cmd.settings.update(|p| {
                p.chat.model.clone_from(&self.model);
                p.chat.system_prompt.clone_from(&self.system_prompt);
                p.chat.temperature = self.temperature;
                p.chat.context_length = self.ctx_len;
                p.chat.gpu = self.gpu;
                p.chat.think = self.think;
            });
        }
    }

    /// Übernimmt eine beendete Antwort: Der gespeicherte Chat ist jetzt vollständig.
    fn collect_finished_turn(&mut self) {
        let Some(done) = self.turn.as_ref().and_then(|turn| turn.live.lock().done.clone()) else { return };
        let Some(turn) = self.turn.take() else { return };
        let chat = turn.live.lock().chat.clone();
        match chat {
            // Der Fehler einer gespeicherten Antwort steht in ihrer Nachricht.
            Some(id) => self.open_chat(&id),
            None => {
                // Vor dem Speichern gescheitert (z. B. Modell nicht gefunden): die Frage zurückgeben.
                self.notice = done;
                self.input = turn.question;
            }
        }
        self.refresh_chats();
    }

    /// Bricht die laufende Antwort ab. Was schon geschrieben ist, bleibt als unterbrochen gespeichert.
    pub fn stop(&mut self) {
        if let Some(turn) = &self.turn {
            turn.cancel.cancel();
        }
    }

    /// `chat.send` in den offenen (oder einen neuen) gespeicherten Chat.
    fn send(&mut self, question: String) {
        self.notice = None;
        let args = ChatArgs {
            model: self.model.clone(),
            prompt: Some(question.clone()),
            system: (!self.system_prompt.trim().is_empty()).then(|| self.system_prompt.clone()),
            chat: Some(self.chat.clone().unwrap_or_else(|| NEW_CHAT.to_string())),
            temperature: Some(self.temperature as f32),
            context_length: (self.ctx_len > 0).then_some(self.ctx_len),
            gpu: self.gpu,
            think: self.think.as_option(),
            ..Default::default()
        };

        let live: Shared<Turn> = Shared::default();
        let cancel = CancellationToken::new();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let cmd = self.core.cmd.clone().with_progress(tx).with_cancel(cancel.clone());
        let (ctx, shared) = (self.core.ctx.clone(), live.clone());
        self.core.rt.spawn(async move {
            let answer = llmc_commands::chat(&cmd, args);
            tokio::pin!(answer);
            let result = loop {
                tokio::select! {
                    biased;
                    Some(p) = rx.recv() => {
                        apply(&shared, p);
                        ctx.request_repaint();
                    }
                    r = &mut answer => break r,
                }
            };
            while let Ok(p) = rx.try_recv() {
                apply(&shared, p);
            }
            shared.lock().done = Some(result.err().map(|e| e.message));
            ctx.request_repaint();
        });
        self.turn = Some(Running { live, cancel, question });
    }
}

fn apply(live: &Shared<Turn>, p: Progress) {
    let mut l = live.lock();
    match p {
        Progress::Stored { chat } => l.chat = Some(chat),
        Progress::Chat { event } => match event {
            Event::Status { phase, note } => l.phase = Some((phase, note)),
            Event::Heartbeat => l.waited += HEARTBEAT_SECONDS,
            Event::Reasoning { text } => l.reasoning.push_str(&text),
            Event::Delta { text } => l.text.push_str(&text),
            // Abschluss und Fehler kommen als Ergebnis des Befehls.
            Event::Done { .. } | Event::Error { .. } => {}
        },
        Progress::Bytes { .. } => {}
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
fn live_turn(ui: &mut Ui, name: &str, turn: &Turn) {
    let t = turn;
    if !t.text.is_empty() {
        let m = Msg { role: Role::Assistant, text: t.text.clone(), reasoning: t.reasoning.clone(), metrics: None, error: None, interrupted: false };
        message(ui, name, &m, true, false);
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
                    f("reasoning… ({n} characters)", &[("n", &t.reasoning.chars().count().to_string())])
                } else {
                    let base = match &t.phase {
                        Some((p, Some(n))) => format!("{} – {n}", llmc_l10n::t(p.label())),
                        Some((p, None)) => llmc_l10n::t(p.label()).to_string(),
                        None => llmc_l10n::t("waiting").to_string(),
                    };
                    if t.waited > 0 { format!("{base} {}", f("({n} s)", &[("n", &t.waited.to_string())])) } else { base }
                };
                Text::new(label).shade(craft::ui::display::Shade::Muted).show(ui);
            });
            if !t.reasoning.is_empty() {
                let skip = t.reasoning.chars().count().saturating_sub(REASONING_TAIL);
                let tail: String = t.reasoning.chars().skip(skip).collect();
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

/// Eine Nachricht. `true`, wenn „Erneut fragen“ geklickt wurde.
fn message(ui: &mut Ui, name: &str, m: &Msg, live: bool, offer_again: bool) -> bool {
    let pal = Pal::of(ui);
    let (text, reasoning, metrics, error) = (m.text.as_str(), m.reasoning.as_str(), m.metrics.as_ref(), m.error.as_deref());
    let mut again = false;
    match m.role {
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
                        let label = f("Reasoning · {n} characters", &[("n", &reasoning.chars().count().to_string())]);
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
                    if m.interrupted {
                        ui.add_space(4.0);
                        Notice::new(Tone::Warn, t("This answer was interrupted and is incomplete. It is not sent to the model again.")).show(ui);
                    }
                    if offer_again && (m.interrupted || error.is_some()) {
                        ui.add_space(4.0);
                        again = ghost(ui, "refresh", t("Ask again"));
                    }
                    if !live && (!text.is_empty() || metrics.is_some()) {
                        ui.add_space(2.0);
                        ui.horizontal(|ui| {
                            if !text.is_empty() {
                                let r = Button::new(t("Copy"))
                                    .icon(kit::icon("copy"))
                                    .variant(craft::theme::variant::Variant::GHOST)
                                    .size(craft::theme::ControlSize::Sm)
                                    .show(ui);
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
    again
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
                let r = Button::new(t("Copy"))
                    .icon(kit::icon("copy"))
                    .variant(craft::theme::variant::Variant::GHOST)
                    .size(craft::theme::ControlSize::Sm)
                    .show(ui);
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

fn seconds(ms: f64) -> String {
    kit::decimal(ms / 1000.0, 1)
}

fn metrics_line(m: &Metrics) -> String {
    let mut parts = Vec::new();
    if let Some(v) = m.tokens_per_second.get() {
        parts.push(f("{n} tokens/s", &[("n", &kit::decimal(*v, 1))]));
    }
    if let Some(n) = m.completion_tokens.get() {
        parts.push(f("{n} tokens", &[("n", &n.to_string())]));
    }
    if let Some(v) = m.time_to_first_token_ms.get() {
        parts.push(f("first token after {n} s", &[("n", &seconds(*v))]));
    }
    if let Some(v) = m.load_ms.get().filter(|v| **v >= 100.0) {
        parts.push(f("loading {n} s", &[("n", &seconds(*v))]));
    }
    if let Some(v) = m.total_ms.get() {
        parts.push(f("total {n} s", &[("n", &seconds(*v))]));
    }
    parts.join(" · ")
}

/// Eine Erklärung unter einer Einstellung.
fn help(ui: &mut Ui, text: &str) {
    Text::new(text.to_string()).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
}

/// Ein Posten der Speicherrechnung: links, was es ist, rechts, wie viel.
fn part(ui: &mut Ui, label: &str, value: String) {
    ui.horizontal(|ui| {
        Text::new(label.to_string()).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            Text::new(value).role(craft::theme::TypeRole::Caption).show(ui);
        });
    });
}

fn verdict_tone(v: Verdict) -> Tone {
    match v {
        Verdict::Fits => Tone::Good,
        Verdict::Tight | Verdict::PartialCpu => Tone::Warn,
        Verdict::TooLarge => Tone::Bad,
        Verdict::NotEstimable => Tone::Neutral,
    }
}

/// Die Vorschau in einem Satz, für den Tooltip der Ampel.
fn plan_line(p: &LoadPlan) -> String {
    let place = match p.compute {
        Compute::Gpu => t("graphics memory"),
        Compute::Cpu => t("main memory"),
    };
    f(
        "Needs {need} of {free} free {place}. Details under Settings.",
        &[("need", &p.report.total_bytes.show(|b| human_bytes(*b))), ("free", &p.free_bytes().show(|b| human_bytes(*b))), ("place", place)],
    )
}

/// Ein Hinweis zu einer Vorschau, als Satz.
fn note_text(n: PlanNote) -> &'static str {
    match n {
        PlanNote::NoGpuFound => t("No graphics card was found, so the model computes on the CPU."),
        PlanNote::BuiltInEngineIsCpuOnly => {
            t("The built-in engine computes on the CPU. The graphics card is used by llama-server, Ollama and LM Studio.")
        }
        PlanNote::SameModelOnGpuAvailable => t("The same file can run on the graphics card through llama-server. “Optimize” switches to it."),
        PlanNote::GpuBackendMissing => t("To use the graphics card, install llama-server; System says where to put it."),
        PlanNote::GpuTurnedOff => t("The graphics card is switched off in the settings, so the model computes on the CPU."),
        PlanNote::SettingsOnlyApplyOnLoad => t("LM Studio takes context and GPU only when it loads a model; set them there."),
        PlanNote::SizeOnlyEstimate => t("This backend does not expose the model file, so only its size is known and the total cannot be estimated."),
        PlanNote::ContextAboveModelMaximum => t("The context is longer than the model supports."),
    }
}
