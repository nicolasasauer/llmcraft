//! Chat: links die gespeicherten Chats, in der Mitte Verlauf, Eingabe, Phasen
//! des Sendevorgangs, Denkschritte und Messwerte; rechts der Inspector mit den
//! Einstellungen.
//!
//! Die Datenbank ist die Wahrheit (`llmc-store`): Die Frage wird gespeichert,
//! bevor die Anfrage rausgeht, die Antwort während des Streams fortgeschrieben.
//! Der Verlauf wird nach jeder Antwort aus der Datenbank neu gelesen.

use crate::app::{button, primary, Core};
use crate::state::Shared;
use craft::theme::variant::Tone;
use craft::ui::contract::{Bind, Entry, Props as _, Show as _, Sizing};
use craft::ui::display::{Spinner, Text};
use craft::ui::notices::Notice;
use craft::ui::pickers::Select;
use craft::ui::text::TextField;
use craft::ui::value_drag::Slider;
use egui::Ui;
use futures_util::StreamExt;
use llmc_core::{ChatRequest, Event, GpuMode, LoadOptions, Metrics, Phase, Role, Sampling};
use llmc_engine::ModelEntry;
use llmc_store::{AnswerWriter, ChatId, ChatSummary, MessageId, RequestSettings, Status, Store, StoredMessage};
use std::sync::Arc;

/// Live-Stand der laufenden Antwort für die Anzeige. Gespeichert wird
/// parallel über den [`AnswerWriter`].
#[derive(Clone, Default)]
struct Turn {
    phase: Option<(Phase, Option<String>)>,
    waited: u32,
    text: String,
    reasoning: String,
    /// Schreibfehler der Datenbank, falls einer auftrat.
    save_error: Option<String>,
    done: bool,
}

struct Running {
    turn: Shared<Turn>,
    handle: tokio::task::JoinHandle<()>,
    /// Die Antwort in der Datenbank.
    answer: MessageId,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Think {
    Auto,
    On,
    Off,
}

pub struct Workbench {
    core: Core,
    store: Arc<Store>,
    /// Warum Chats nur im Speicher liegen, falls die Datei nicht aufging.
    store_problem: Option<String>,
    chats: Vec<ChatSummary>,
    /// Der offene Chat; `None` = neuer Chat, der beim ersten Senden entsteht.
    chat: Option<ChatId>,
    messages: Vec<StoredMessage>,
    /// Hinweis zur letzten Aktion (z. B. Modell fehlt, Datenbankfehler).
    notice: Option<String>,
    confirm_delete: Option<ChatId>,
    model: String,
    input: String,
    turn: Option<Running>,
    system_prompt: String,
    temperature: f64,
    /// Eigene Sampling-Werte statt der Vorgaben des Backends.
    custom_sampling: bool,
    top_p: f64,
    top_k: f64,
    min_p: f64,
    repeat_penalty: f64,
    repeat_last_n: f64,
    ctx_len: u32,
    gpu: GpuMode,
    think: Think,
}

const CONTEXTS: [u32; 7] = [0, 2048, 4096, 8192, 16384, 32768, 65536];

impl Workbench {
    pub fn new(core: Core) -> Self {
        let (store, store_problem) = match Store::open_default() {
            Ok(s) => (s, None),
            Err(e) => (
                Store::open_in_memory().expect("SQLite im Speicher"),
                Some(format!("Chats werden nicht gespeichert: {e}")),
            ),
        };
        // Beim Start: hängengebliebene Antworten als unterbrochen markieren.
        let notice = store.recover_interrupted().err().map(|e| e.to_string());
        let mut wb = Workbench {
            core,
            store: Arc::new(store),
            store_problem,
            chats: Vec::new(),
            chat: None,
            messages: Vec::new(),
            notice,
            confirm_delete: None,
            model: String::new(),
            input: String::new(),
            turn: None,
            system_prompt: String::new(),
            temperature: 0.7,
            // Startwerte wie bei llama.cpp; gesendet nur mit „eigene Werte“.
            custom_sampling: false,
            top_p: 0.95,
            top_k: 40.0,
            min_p: 0.05,
            repeat_penalty: 1.0,
            repeat_last_n: 64.0,
            ctx_len: 0,
            gpu: GpuMode::Auto,
            think: Think::Auto,
        };
        wb.reload_chats();
        wb
    }

    pub fn select_model(&mut self, full_name: String) {
        if self.model != full_name {
            self.model = full_name;
            self.new_chat();
        }
    }

    /// Leert die Ansicht; der Chat entsteht beim ersten Senden.
    fn new_chat(&mut self) {
        self.stop();
        self.chat = None;
        self.messages.clear();
        self.notice = None;
    }

    fn open_chat(&mut self, id: ChatId) {
        self.stop();
        self.notice = None;
        // Eine Antwort eines anderen Prozesses, der inzwischen weg ist.
        if let Err(e) = self.store.recover_interrupted() {
            self.notice = Some(e.to_string());
        }
        match self.store.chat(id) {
            Ok(Some(c)) => {
                self.chat = Some(id);
                self.model = c.model;
                self.system_prompt = c.system_prompt.unwrap_or_default();
                self.reload_messages();
            }
            Ok(None) => self.notice = Some(format!("Chat {id} gibt es nicht mehr")),
            Err(e) => self.notice = Some(e.to_string()),
        }
        self.reload_chats();
    }

    fn delete_chat(&mut self, id: ChatId) {
        if self.chat == Some(id) {
            self.new_chat();
        }
        if let Err(e) = self.store.delete_chat(id) {
            self.notice = Some(e.to_string());
        }
        self.reload_chats();
    }

    fn reload_chats(&mut self) {
        match self.store.list_chats() {
            Ok(c) => self.chats = c,
            Err(e) => self.notice = Some(e.to_string()),
        }
    }

    fn reload_messages(&mut self) {
        let Some(id) = self.chat else {
            self.messages.clear();
            return;
        };
        match self.store.messages(id) {
            Ok(m) => self.messages = m,
            Err(e) => self.notice = Some(e.to_string()),
        }
    }

    /// Modellwahl für die Optionsleiste.
    pub fn model_picker(&mut self, ui: &mut Ui) {
        let models = self.core.models.get();
        let Some(list) = models.ready() else {
            Spinner::new().show(ui);
            return;
        };
        let mut entries: Vec<Entry<String>> = vec![Entry::new(String::new(), "Modell wählen …")];
        entries.extend(list.models.iter().map(|m| Entry::new(m.full_name(), m.full_name())));
        let before = self.model.clone();
        Select::new("Modell", Bind::bound(&mut self.model), &entries).show(ui);
        if self.model != before {
            self.new_chat();
        }
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        self.collect_finished_turn();
        let full = ui.available_size();
        let inspector_w = 280.0;
        let list_w = 220.0;
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(egui::vec2(list_w, full.y), egui::Layout::top_down(egui::Align::Min), |ui| {
                ui.set_width(list_w);
                self.chat_list(ui)
            });
            ui.separator();
            ui.allocate_ui_with_layout(
                egui::vec2((full.x - inspector_w - list_w - 48.0).max(200.0), full.y),
                egui::Layout::top_down(egui::Align::Min),
                |ui| self.chat(ui),
            );
            ui.separator();
            ui.allocate_ui_with_layout(egui::vec2(inspector_w, full.y), egui::Layout::top_down(egui::Align::Min), |ui| self.inspector(ui));
        });
    }

    /// Links: die gespeicherten Chats.
    fn chat_list(&mut self, ui: &mut Ui) {
        if button(ui, "Neuer Chat") {
            self.new_chat();
        }
        ui.add_space(6.0);
        let mut open = None;
        let mut delete = None;
        egui::ScrollArea::vertical().id_salt("chats").auto_shrink([false, false]).show(ui, |ui| {
            if self.chats.is_empty() {
                Text::new("Noch keine Chats.").shade(craft::ui::display::Shade::Muted).show(ui);
            }
            for c in &self.chats {
                let selected = self.chat == Some(c.id);
                if self.confirm_delete == Some(c.id) {
                    Text::new(format!("„{}“ löschen?", short(&c.title, 24))).show(ui);
                    ui.horizontal(|ui| {
                        if button(ui, "Löschen") {
                            delete = Some(c.id);
                        }
                        if button(ui, "Behalten") {
                            self.confirm_delete = None;
                        }
                    });
                    continue;
                }
                let title = if c.title.is_empty() { "(leer)".to_string() } else { short(&c.title, 28) };
                if ui.selectable_label(selected, title).on_hover_text(&c.title).clicked() {
                    open = Some(c.id);
                }
                Text::new(short(&c.model, 30)).shade(craft::ui::display::Shade::Muted).role(craft::theme::TypeRole::Caption).show(ui);
                if selected && self.turn.is_none() && button(ui, "Löschen") {
                    self.confirm_delete = Some(c.id);
                }
                ui.add_space(4.0);
            }
        });
        if let Some(id) = delete {
            self.confirm_delete = None;
            self.delete_chat(id);
        }
        if let Some(id) = open.filter(|id| self.chat != Some(*id)) {
            self.open_chat(id);
        }
    }

    fn chat(&mut self, ui: &mut Ui) {
        if let Some(p) = &self.store_problem {
            Notice::new(Tone::Warn, p.clone()).show(ui);
        }
        if let Some(n) = &self.notice {
            Notice::new(Tone::Bad, n.clone()).show(ui);
        }
        if self.model.is_empty() {
            Notice::new(Tone::Info, "Oben ein Modell wählen oder in der Bibliothek auf „Chatten“ klicken.").show(ui);
            return;
        }
        let input_h = 72.0;
        let mut regenerate = None;
        egui::ScrollArea::vertical()
            .id_salt("chat")
            .stick_to_bottom(true)
            .auto_shrink([false, false])
            .max_height((ui.available_height() - input_h).max(80.0))
            .show(ui, |ui| {
                let own = self.turn.as_ref().map(|r| r.answer);
                let last = self.messages.last().map(|m| m.id);
                for m in &self.messages {
                    if Some(m.id) == own {
                        continue; // läuft gerade: unten live
                    }
                    stored_message(ui, m);
                    let failed = matches!(m.status, Status::Interrupted | Status::Error | Status::Cancelled);
                    if failed && m.role == Role::Assistant && Some(m.id) == last && own.is_none() && button(ui, "Neu generieren") {
                        regenerate = Some(m.id);
                    }
                }
                if let Some(r) = &self.turn {
                    let t = r.turn.get();
                    if t.text.is_empty() && !t.reasoning.is_empty() {
                        // Live: das Ende der Denkschritte zeigen, damit man sieht, dass es vorangeht.
                        Text::new("Modell").role(craft::theme::TypeRole::SectionCaption).show(ui);
                        ui.horizontal(|ui| {
                            Spinner::new().show(ui);
                            Text::new(format!("denkt … ({} Zeichen)", t.reasoning.chars().count())).shade(craft::ui::display::Shade::Muted).show(ui);
                        });
                        let tail: String = {
                            let chars: Vec<char> = t.reasoning.chars().collect();
                            chars[chars.len().saturating_sub(400)..].iter().collect()
                        };
                        Text::new(tail).shade(craft::ui::display::Shade::Muted).role(craft::theme::TypeRole::Caption).show(ui);
                    } else if t.text.is_empty() {
                        ui.horizontal(|ui| {
                            Spinner::new().show(ui);
                            let label = match &t.phase {
                                Some((p, Some(n))) => format!("{} – {n}", p.label()),
                                Some((p, None)) => p.label().to_string(),
                                None => "wartet".into(),
                            };
                            let waited = if t.waited > 0 { format!(" ({} s)", t.waited) } else { String::new() };
                            Text::new(format!("{label}{waited}")).shade(craft::ui::display::Shade::Muted).show(ui);
                        });
                    } else {
                        message(ui, Role::Assistant, &t.text, &t.reasoning, None, None);
                    }
                }
            });
        if let Some(id) = regenerate {
            self.regenerate(id);
        }

        ui.separator();
        let busy = self.turn.is_some();
        let mut send = false;
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 200.0).max(120.0);
            ui.allocate_ui_with_layout(egui::vec2(w, 32.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
                let out = TextField::new("Nachricht", Bind::bound(&mut self.input))
                    .placeholder("Nachricht an das Modell")
                    .sizing(Sizing::FillWidth)
                    .show(ui);
                send |= out.submitted;
            });
            if busy {
                if button(ui, "Stopp") {
                    self.stop();
                }
            } else {
                send |= primary(ui, "Senden", !self.input.trim().is_empty());
            }
        });
        if send && !busy && !self.input.trim().is_empty() {
            self.send();
        }
    }

    fn inspector(&mut self, ui: &mut Ui) {
        Text::new("Einstellungen").role(craft::theme::TypeRole::Heading).show(ui);
        ui.add_space(8.0);
        Text::new("System-Prompt").role(craft::theme::TypeRole::Label).show(ui);
        TextField::new("System-Prompt", Bind::bound(&mut self.system_prompt)).lines(4).placeholder("optional").sizing(Sizing::FillWidth).show(ui);
        ui.add_space(8.0);
        Text::new(format!("Temperatur: {:.2}", self.temperature)).role(craft::theme::TypeRole::Label).show(ui);
        Slider::new(Bind::bound(&mut self.temperature), 0.0..=2.0).show(ui);
        ui.add_space(8.0);
        self.sampling_controls(ui);
        ui.add_space(8.0);
        let ctx_entries: Vec<Entry<u32>> =
            CONTEXTS.iter().map(|&c| Entry::new(c, if c == 0 { "Vorgabe".to_string() } else { format!("{c} Tokens") })).collect();
        Text::new("Kontext").role(craft::theme::TypeRole::Label).show(ui);
        Select::new("Kontext", Bind::bound(&mut self.ctx_len), &ctx_entries).show(ui);
        ui.add_space(8.0);
        let gpu_entries = [Entry::new(GpuMode::Auto, "automatisch"), Entry::new(GpuMode::Max, "alles auf die GPU"), Entry::new(GpuMode::Off, "nur CPU")];
        Text::new("GPU").role(craft::theme::TypeRole::Label).show(ui);
        Select::new("GPU", Bind::bound(&mut self.gpu), &gpu_entries).show(ui);
        ui.add_space(8.0);
        let think_entries = [Entry::new(Think::Auto, "je nach Modell"), Entry::new(Think::On, "an"), Entry::new(Think::Off, "aus")];
        Text::new("Denkschritte").role(craft::theme::TypeRole::Label).show(ui);
        Select::new("Denkschritte", Bind::bound(&mut self.think), &think_entries).show(ui);
        if self.model.starts_with("lmstudio/") && (self.ctx_len != 0 || self.gpu != GpuMode::Auto) {
            ui.add_space(8.0);
            Notice::new(Tone::Warn, "LM Studio übernimmt Kontext und GPU nur beim Laden; die Anfrage wird abgelehnt.").show(ui);
        }
        if self.model.starts_with("llmcraft/") && self.gpu == GpuMode::Max {
            ui.add_space(8.0);
            Notice::new(Tone::Info, "Die eigene Engine rechnet derzeit auf der CPU.").show(ui);
        }
    }

    /// top-p, top-k, min-p und Wiederholungsstrafe; eingeklappt hinter „Vorgabe des Backends“.
    fn sampling_controls(&mut self, ui: &mut Ui) {
        let entries = [Entry::new(false, "Vorgabe des Backends"), Entry::new(true, "eigene Werte")];
        Text::new("Sampling").role(craft::theme::TypeRole::Label).show(ui);
        Select::new("Sampling", Bind::bound(&mut self.custom_sampling), &entries).show(ui);
        if !self.custom_sampling {
            return;
        }
        let label = |ui: &mut Ui, t: String| Text::new(t).role(craft::theme::TypeRole::Label).show(ui);
        label(ui, format!("top-p: {:.2}", self.top_p));
        Slider::new(Bind::bound(&mut self.top_p), 0.0..=1.0).step(0.01).show(ui);
        label(ui, if self.top_k == 0.0 { "top-k: aus".into() } else { format!("top-k: {}", self.top_k as u32) });
        Slider::new(Bind::bound(&mut self.top_k), 0.0..=200.0).step(1.0).show(ui);
        let lmstudio = self.model.starts_with("lmstudio/");
        if !lmstudio {
            label(ui, format!("min-p: {:.2}", self.min_p));
            Slider::new(Bind::bound(&mut self.min_p), 0.0..=0.5).step(0.01).show(ui);
        }
        label(ui, if self.repeat_penalty == 1.0 { "Wiederholungsstrafe: aus".into() } else { format!("Wiederholungsstrafe: {:.2}", self.repeat_penalty) });
        Slider::new(Bind::bound(&mut self.repeat_penalty), 0.5..=2.0).step(0.01).show(ui);
        if !lmstudio {
            label(ui, format!("Strafe gilt für die letzten {} Tokens", self.repeat_last_n as u32));
            Slider::new(Bind::bound(&mut self.repeat_last_n), 0.0..=512.0).step(8.0).show(ui);
        } else {
            Notice::new(Tone::Info, "LM Studio kennt weder min-p noch ein Fenster für die Strafe; beides wird nicht gesendet.").show(ui);
        }
    }

    fn sampling(&self) -> Sampling {
        let mut s = Sampling { temperature: Some(self.temperature as f32), ..Default::default() };
        if self.custom_sampling {
            let lmstudio = self.model.starts_with("lmstudio/");
            s.top_p = Some(self.top_p as f32);
            s.top_k = Some(self.top_k.round() as u32);
            s.min_p = (!lmstudio).then_some(self.min_p as f32);
            s.repeat_penalty = Some(self.repeat_penalty as f32);
            s.repeat_last_n = (!lmstudio).then_some(self.repeat_last_n.round() as u32);
        }
        s
    }

    /// Ist die Antwort fertig, steht sie schon in der Datenbank: neu lesen.
    fn collect_finished_turn(&mut self) {
        let finished = self.turn.as_ref().is_some_and(|r| r.turn.lock().done);
        if finished {
            let r = self.turn.take().expect("geprüft");
            if let Some(e) = r.turn.lock().save_error.take() {
                self.notice = Some(format!("Antwort nicht vollständig gespeichert: {e}"));
            }
            self.reload_messages();
            self.reload_chats();
        }
    }

    /// Bricht die laufende Antwort ab. Der Schreiber speichert beim Verwerfen
    /// den bisherigen Stand als „abgebrochen“; darauf wird kurz gewartet.
    fn stop(&mut self) {
        if let Some(r) = self.turn.take() {
            r.handle.abort();
            let _ = self.core.rt.block_on(r.handle);
            self.reload_messages();
            self.reload_chats();
        }
    }

    fn model_entry(&mut self) -> Option<ModelEntry> {
        let models = self.core.models.get();
        let entry = models.ready().and_then(|l| l.models.iter().find(|m| m.full_name() == self.model).cloned());
        if entry.is_none() {
            self.notice = Some(format!("Modell {} nicht mehr vorhanden", self.model));
        }
        entry
    }

    fn send(&mut self) {
        let Some(entry) = self.model_entry() else { return };
        self.notice = None;
        let system = Some(self.system_prompt.as_str()).filter(|s| !s.trim().is_empty());
        let saved = (|| -> llmc_store::Result<(ChatId, MessageId)> {
            let chat = match self.chat {
                Some(c) => {
                    self.store.set_system_prompt(c, system)?;
                    c
                }
                None => self.store.create_chat(&self.model, system)?,
            };
            // Die Frage liegt in der Datenbank, bevor die Anfrage rausgeht.
            let q = self.store.add_user_message(chat, &self.input)?;
            Ok((chat, q))
        })();
        match saved {
            Ok((chat, q)) => {
                self.chat = Some(chat);
                self.input.clear();
                self.start_answer(chat, q, entry);
            }
            Err(e) => self.notice = Some(e.to_string()),
        }
        self.reload_chats();
    }

    /// Verwirft eine gescheiterte oder unterbrochene Antwort und fragt neu.
    fn regenerate(&mut self, answer: MessageId) {
        let Some(chat) = self.chat else { return };
        let Some(parent) = self.messages.iter().find(|m| m.id == answer).and_then(|m| m.parent_id) else { return };
        let Some(entry) = self.model_entry() else { return };
        self.notice = None;
        if let Err(e) = self.store.delete_message(answer) {
            self.notice = Some(e.to_string());
            return;
        }
        self.start_answer(chat, parent, entry);
    }

    /// Legt die Antwort auf `question` an und startet den Stream.
    fn start_answer(&mut self, chat: ChatId, question: MessageId, entry: ModelEntry) {
        // Sampling, Ladeoptionen und Denkschritte stehen bei der Antwort.
        let settings = RequestSettings {
            sampling: self.sampling(),
            load: LoadOptions { context_length: (self.ctx_len > 0).then_some(self.ctx_len), gpu: self.gpu, keep_alive: None },
            think: match self.think {
                Think::Auto => None,
                Think::On => Some(true),
                Think::Off => Some(false),
            },
        };
        let prepared = self
            .store
            .prompt_history(chat)
            .and_then(|h| Ok((h, self.store.begin_answer(chat, question, &self.model, &settings)?)));
        let (history, answer) = match prepared {
            Ok(p) => p,
            Err(e) => {
                self.notice = Some(e.to_string());
                return;
            }
        };
        self.reload_messages();
        let req = ChatRequest {
            model: entry.id.clone(),
            messages: history,
            sampling: settings.sampling,
            load: settings.load,
            think: settings.think,
            tools: Vec::new(),
        };

        let turn: Shared<Turn> = Shared::default();
        let (engine, ctx, t2) = (self.core.engine.clone(), self.core.ctx.clone(), turn.clone());
        // Wird die Aufgabe abgebrochen (Stopp), speichert der Schreiber beim
        // Verwerfen den bisherigen Stand als „abgebrochen“.
        let mut writer = AnswerWriter::new(self.store.clone(), answer);
        let handle = self.core.rt.spawn(async move {
            let stream = engine.chat(&entry, req);
            futures_util::pin_mut!(stream);
            while let Some(ev) = stream.next().await {
                // Erst speichern, dann anzeigen: „fertig“ heißt, es steht in der Datenbank.
                writer.on_event(&ev);
                let mut t = t2.lock();
                match ev {
                    Event::Status { phase, note } => t.phase = Some((phase, note)),
                    Event::Heartbeat => t.waited += 10,
                    Event::Reasoning { text } => t.reasoning.push_str(&text),
                    Event::Delta { text } => t.text.push_str(&text),
                    Event::Done { .. } | Event::Error { .. } => {
                        t.save_error = writer.write_error().map(str::to_string);
                        t.done = true;
                    }
                    // Die Werkbank schickt (noch) keine Tools mit.
                    Event::ToolCall { .. } | Event::ToolResult { .. } | Event::ApprovalNeeded { .. } => {}
                }
                drop(t);
                ctx.request_repaint();
            }
            writer.fail(Status::Error, "Antwortstrom endete ohne Abschluss");
            let mut t = t2.lock();
            t.save_error = writer.write_error().map(str::to_string);
            t.done = true;
            drop(t);
            ctx.request_repaint();
        });
        self.turn = Some(Running { turn, handle, answer });
    }
}

/// Kurzfassung für schmale Spalten.
fn short(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut t: String = s.chars().take(max.saturating_sub(1)).collect();
    t.push('…');
    t
}

/// Eine gespeicherte Nachricht mit ihrem Zustand.
fn stored_message(ui: &mut Ui, m: &StoredMessage) {
    let reason = || m.error.clone().unwrap_or_default();
    let notice = match m.status {
        Status::Complete => None,
        Status::Streaming => Some((Tone::Info, "Antwort läuft noch (in einem anderen Fenster oder Prozess)".to_string())),
        Status::Interrupted => Some((Tone::Warn, format!("Unterbrochen: {}", reason()))),
        Status::Cancelled => Some((Tone::Warn, "abgebrochen".to_string())),
        Status::Error => Some((Tone::Bad, reason())),
    };
    message(ui, m.role, &m.content, &m.reasoning, m.metrics.as_ref(), notice);
    for c in &m.tool_calls {
        Text::new(format!("ruft Tool {} auf: {}", c.name, c.arguments))
            .shade(craft::ui::display::Shade::Muted)
            .role(craft::theme::TypeRole::Caption)
            .show(ui);
    }
}

fn message(ui: &mut Ui, role: Role, text: &str, reasoning: &str, metrics: Option<&Metrics>, notice: Option<(Tone, String)>) {
    ui.add_space(6.0);
    let who = match role {
        Role::User => "Du",
        Role::Assistant => "Modell",
        Role::System => "System",
        Role::Tool => "Tool",
    };
    Text::new(who).role(craft::theme::TypeRole::SectionCaption).show(ui);
    if !reasoning.is_empty() {
        egui::CollapsingHeader::new("Denkschritte").id_salt(ui.next_auto_id()).default_open(false).show(ui, |ui| {
            Text::new(reasoning.to_string()).shade(craft::ui::display::Shade::Muted).show(ui);
        });
    }
    if !text.is_empty() {
        ui.add(egui::Label::new(text).selectable(true).wrap());
    }
    if let Some((tone, n)) = notice {
        Notice::new(tone, n).show(ui);
    }
    if let Some(m) = metrics {
        Text::new(metrics_line(m)).shade(craft::ui::display::Shade::Muted).role(craft::theme::TypeRole::Caption).show(ui);
    }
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
    parts.join(" · ")
}
