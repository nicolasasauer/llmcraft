//! Chat: links die gespeicherten Chats, in der Mitte Verlauf und Eingabe mit
//! den Phasen des Sendevorgangs, Denkschritten und Messwerten, rechts der
//! Inspector mit den Einstellungen.
//!
//! Der Chat-Speicher ist die Wahrheit: `chat.send` speichert die Frage, bevor
//! das Modell läuft, und die Antwort, während sie entsteht. Die Ansicht zeigt
//! den gespeicherten Chat und darüber nur, was gerade live dazukommt.

use crate::app::{Core, button, gap, primary, row, width};
use crate::state::{Loadable, Shared};
use craft::theme::TypeRole;
use craft::theme::variant::Tone;
use craft::ui::contract::{Bind, Entry, Gap, LeastWidth, Props as _, Show as _, Sizing};
use craft::ui::controls::disclosure::Disclosure;
use craft::ui::display::{Shade, Spinner, Text};
use craft::ui::notices::Notice;
use craft::ui::pickers::Select;
use craft::ui::text::{SelectableText, TextField};
use craft::ui::value_drag::Slider;
use egui::Ui;
use llmc_commands::{CancellationToken, Chat, ChatArgs, ChatIdArgs, ChatSummary, ChatsListArgs, MessageState, NEW_CHAT, Progress, StoredMessage, Think};
use llmc_core::{Event, GpuMode, Metrics, Phase, Role};
use llmc_l10n::{f, t};

/// Kontextlängen zur Auswahl, in Tokens; 0 überlässt sie dem Backend.
const CONTEXTS: [u32; 7] = [0, 2048, 4096, 8192, 16384, 32768, 65536];
/// Wie viele Zeichen vom Ende der Denkschritte live gezeigt werden.
const REASONING_TAIL: usize = 400;
/// Sekunden zwischen zwei Lebenszeichen der Engine.
const HEARTBEAT_SECONDS: u32 = 10;
/// Zeilen des Eingabefelds für den System-Prompt.
const SYSTEM_PROMPT_LINES: usize = 4;

/// Was von einer laufenden Antwort schon da ist.
#[derive(Clone, Default)]
struct Live {
    phase: Option<(Phase, Option<String>)>,
    waited: u32,
    text: String,
    reasoning: String,
    /// Der gespeicherte Chat, sobald die Frage gespeichert ist.
    chat: Option<String>,
    /// Gesetzt, wenn der Befehl zu Ende ist: sein Fehler, falls er einen hatte.
    done: Option<Option<String>>,
}

struct Turn {
    live: Shared<Live>,
    cancel: CancellationToken,
    question: String,
}

pub struct Workbench {
    core: Core,
    model: String,
    chats: Shared<Loadable<Vec<ChatSummary>>>,
    /// Der offene gespeicherte Chat; `None` ist ein neuer, noch leerer Chat.
    chat: Option<Chat>,
    input: String,
    turn: Option<Turn>,
    /// Ein Fehler, der zu keiner gespeicherten Nachricht gehört.
    notice: Option<String>,
    system_prompt: String,
    temperature: f64,
    ctx_len: u32,
    gpu: GpuMode,
    think: Think,
}

impl Workbench {
    pub fn new(core: Core) -> Self {
        let prefs = core.cmd.settings.get().chat;
        let wb = Workbench {
            core,
            model: prefs.model,
            chats: Shared::default(),
            chat: None,
            input: String::new(),
            turn: None,
            notice: None,
            system_prompt: prefs.system_prompt,
            temperature: prefs.temperature,
            ctx_len: prefs.context_length,
            gpu: prefs.gpu,
            think: prefs.think,
        };
        wb.refresh_chats();
        wb
    }

    /// `chats.list`
    fn refresh_chats(&self) {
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
        self.chat = None;
        self.notice = None;
    }

    /// `chats.get`
    fn open_chat(&mut self, id: &str) {
        self.stop();
        let id = id.to_string();
        match self.core.rt.block_on(llmc_commands::chats_get(&self.core.cmd, ChatIdArgs { id })) {
            Ok(chat) => {
                self.model = chat.model.clone();
                self.chat = Some(chat);
                self.notice = None;
            }
            Err(e) => self.notice = Some(e.message),
        }
    }

    /// `chats.delete`
    fn delete_chat(&mut self, id: &str) {
        if self.chat.as_ref().is_some_and(|c| c.id == id) {
            self.new_chat();
        }
        match self.core.rt.block_on(llmc_commands::chats_delete(&self.core.cmd, ChatIdArgs { id: id.to_string() })) {
            Ok(_) => self.refresh_chats(),
            Err(e) => self.notice = Some(e.message),
        }
    }

    /// Modellwahl für die Optionsleiste.
    pub fn model_picker(&mut self, ui: &mut Ui) {
        let models = self.core.models.get();
        let Some(list) = models.ready() else {
            Spinner::new().show(ui);
            return;
        };
        let mut entries: Vec<Entry<String>> = vec![Entry::new(String::new(), t("Choose a model…"))];
        entries.extend(list.models.iter().map(|m| Entry::new(m.full_name(), m.full_name())));
        // Das Modell eines gespeicherten Chats kann inzwischen fehlen; die Auswahl zeigt es trotzdem.
        if !self.model.is_empty() && !list.models.iter().any(|m| m.full_name() == self.model) {
            entries.push(Entry::new(self.model.clone(), f("{model} (not installed)", &[("model", &self.model)])));
        }
        Select::new(t("Model"), Bind::bound(&mut self.model), &entries).show(ui);
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        self.collect_finished_turn();
        let full = ui.available_size();
        // Die Seitenspalten sind so breit wie eine angedockte Spalte der Suite, zusammen aber höchstens das halbe Fenster.
        let side = width(ui, LeastWidth::DockColumn).min(full.x / 4.0);
        let column = egui::Layout::top_down(egui::Align::Min);
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(egui::vec2(side, full.y), column, |ui| {
                ui.set_width(side);
                self.chat_list(ui);
            });
            // Was die Trennlinie samt Abständen braucht, braucht die zweite genauso.
            let before = ui.available_width();
            ui.separator();
            let rule = before - ui.available_width();
            let middle = (ui.available_width() - side - rule - ui.spacing().item_spacing.x).max(side);
            ui.allocate_ui_with_layout(egui::vec2(middle, full.y), column, |ui| {
                ui.set_width(middle);
                self.chat(ui);
            });
            ui.separator();
            let rest = ui.available_width();
            ui.allocate_ui_with_layout(egui::vec2(rest, full.y), column, |ui| {
                ui.set_width(rest);
                self.inspector(ui);
            });
        });
        self.remember_settings();
    }

    fn chat_list(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            Text::new(t("Chats")).role(TypeRole::Heading).show(ui);
            if button(ui, t("New chat")) {
                self.new_chat();
            }
        });
        gap(ui, Gap::Stack);
        let chats = self.chats.get();
        let mut open: Option<String> = None;
        let mut delete: Option<String> = None;
        egui::ScrollArea::vertical().id_salt("chats").auto_shrink([false, false]).show(ui, |ui| match chats {
            Loadable::Idle | Loadable::Loading => {
                Spinner::new().show(ui);
            }
            Loadable::Failed(e) => {
                Notice::new(Tone::Bad, e).show(ui);
            }
            Loadable::Ready(list) => {
                if list.is_empty() {
                    Text::new(t("Chats are stored here once you send a message.")).shade(Shade::Muted).show(ui);
                }
                for c in &list {
                    let is_open = self.chat.as_ref().is_some_and(|o| o.id == c.id);
                    let title = if c.title.is_empty() { t("Untitled chat").to_string() } else { c.title.clone() };
                    Text::new(title).role(if is_open { TypeRole::BodyStrong } else { TypeRole::Body }).show(ui);
                    Text::new(c.model.clone()).shade(Shade::Muted).role(TypeRole::Caption).show(ui);
                    ui.horizontal(|ui| {
                        ui.push_id(&c.id, |ui| {
                            if !is_open && button(ui, t("Open")) {
                                open = Some(c.id.clone());
                            }
                            if button(ui, t("Delete")) {
                                delete = Some(c.id.clone());
                            }
                        });
                    });
                    ui.separator();
                }
            }
        });
        if let Some(id) = open {
            self.open_chat(&id);
        }
        if let Some(id) = delete {
            self.delete_chat(&id);
        }
    }

    fn chat(&mut self, ui: &mut Ui) {
        if self.model.is_empty() {
            Notice::new(Tone::Info, t("Choose a model at the top, or click “Chat” in the library.")).show(ui);
            return;
        }
        let input_h = 2.0 * ui.spacing().interact_size.y + 2.0 * Gap::Section.points(ui);
        let mut again: Option<String> = None;
        egui::ScrollArea::vertical()
            .id_salt("chat")
            .stick_to_bottom(true)
            .auto_shrink([false, false])
            .max_height((ui.available_height() - input_h).max(input_h))
            .show(ui, |ui| {
                let stored: &[StoredMessage] = self.chat.as_ref().map_or(&[], |c| c.messages.as_slice());
                // Während eine Antwort läuft, steht sie samt Frage schon im Speicher, aber die
                // geöffnete Fassung des Chats ist die von vor dem Senden.
                for (i, m) in stored.iter().enumerate() {
                    let last = i + 1 == stored.len();
                    if message(ui, i, m, last && self.turn.is_none()) {
                        again = stored.iter().rev().find(|m| m.role == Role::User).map(|m| m.text.clone());
                    }
                }
                if let Some(turn) = &self.turn {
                    message(ui, stored.len(), &StoredMessage::user(turn.question.clone()), false);
                    live(ui, &turn.live.get());
                }
                if let Some(n) = &self.notice {
                    Notice::new(Tone::Bad, n.clone()).show(ui);
                }
            });

        ui.separator();
        let busy = self.turn.is_some();
        let can_send = !self.input.trim().is_empty();
        let (submitted, clicked) = row(
            ui,
            1.0,
            |ui| TextField::new(t("Message"), Bind::bound(&mut self.input)).placeholder(t("Message to the model")).sizing(Sizing::FillWidth).show(ui).submitted,
            |ui| if busy { button(ui, t("Stop")) } else { primary(ui, t("Send"), can_send) },
        );
        if busy && clicked {
            self.stop();
        }
        let send = submitted || (clicked && !busy);
        if send && !busy && !self.input.trim().is_empty() {
            let text = std::mem::take(&mut self.input);
            self.send(text);
        } else if let Some(text) = again
            && !busy
        {
            self.send(text);
        }
    }

    fn inspector(&mut self, ui: &mut Ui) {
        Text::new(t("Settings")).role(TypeRole::Heading).show(ui);
        gap(ui, Gap::Stack);
        Text::new(t("System prompt")).role(TypeRole::Label).show(ui);
        TextField::new(t("System prompt"), Bind::bound(&mut self.system_prompt))
            .lines(SYSTEM_PROMPT_LINES)
            .placeholder(t("optional"))
            .sizing(Sizing::FillWidth)
            .show(ui);
        gap(ui, Gap::Stack);
        Text::new(f("Temperature: {value}", &[("value", &format!("{:.2}", self.temperature))])).role(TypeRole::Label).show(ui);
        Slider::new(Bind::bound(&mut self.temperature), 0.0..=2.0).show(ui);
        gap(ui, Gap::Stack);
        let ctx_entries: Vec<Entry<u32>> =
            CONTEXTS.iter().map(|&c| Entry::new(c, if c == 0 { t("default").to_string() } else { f("{n} tokens", &[("n", &c.to_string())]) })).collect();
        Text::new(t("Context")).role(TypeRole::Label).show(ui);
        Select::new(t("Context"), Bind::bound(&mut self.ctx_len), &ctx_entries).show(ui);
        gap(ui, Gap::Stack);
        let gpu_entries = [Entry::new(GpuMode::Auto, t("automatic")), Entry::new(GpuMode::Max, t("everything on the GPU")), Entry::new(GpuMode::Off, t("CPU only"))];
        Text::new(t("GPU")).role(TypeRole::Label).show(ui);
        Select::new(t("GPU"), Bind::bound(&mut self.gpu), &gpu_entries).show(ui);
        gap(ui, Gap::Stack);
        let think_entries = [Entry::new(Think::Auto, t("up to the model")), Entry::new(Think::On, t("on")), Entry::new(Think::Off, t("off"))];
        Text::new(t("Reasoning")).role(TypeRole::Label).show(ui);
        Select::new(t("Reasoning"), Bind::bound(&mut self.think), &think_entries).show(ui);
        if self.model.starts_with("lmstudio/") && (self.ctx_len != 0 || self.gpu != GpuMode::Auto) {
            gap(ui, Gap::Stack);
            Notice::new(Tone::Warn, t("LM Studio takes context and GPU only when it loads a model; the request will be refused.")).show(ui);
        }
        if self.model.starts_with("llmcraft/") && self.gpu == GpuMode::Max {
            gap(ui, Gap::Stack);
            Notice::new(Tone::Info, t("The built-in engine computes on the CPU for now.")).show(ui);
        }
    }

    /// Merkt sich Modell und Inspector-Werte in den Einstellungen. Geschrieben wird
    /// erst, wenn sich etwas geändert hat und zur Ruhe gekommen ist.
    fn remember_settings(&self) {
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
            Some(id) => {
                // Der Fehler einer gespeicherten Antwort steht in ihrer Nachricht.
                self.open_chat(&id);
            }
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
            chat: Some(self.chat.as_ref().map_or_else(|| NEW_CHAT.to_string(), |c| c.id.clone())),
            temperature: Some(self.temperature as f32),
            context_length: (self.ctx_len > 0).then_some(self.ctx_len),
            gpu: self.gpu,
            think: self.think.as_option(),
            ..Default::default()
        };

        let live: Shared<Live> = Shared::default();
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
        self.turn = Some(Turn { live, cancel, question });
    }
}

fn apply(live: &Shared<Live>, p: Progress) {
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

fn who(role: Role) -> &'static str {
    match role {
        Role::User => t("You"),
        Role::Assistant => t("Model"),
        Role::System => t("System"),
    }
}

/// Die entstehende Antwort.
fn live(ui: &mut Ui, l: &Live) {
    gap(ui, Gap::Stack);
    Text::new(who(Role::Assistant)).role(TypeRole::SectionCaption).show(ui);
    if !l.text.is_empty() {
        reasoning(ui, usize::MAX, &l.reasoning);
        SelectableText::new(who(Role::Assistant), &l.text).multiline().sizing(Sizing::FillWidth).show(ui);
        return;
    }
    if !l.reasoning.is_empty() {
        // Das Ende der Denkschritte zeigen, damit man sieht, dass es vorangeht.
        ui.horizontal(|ui| {
            Spinner::new().show(ui);
            let count = l.reasoning.chars().count().to_string();
            Text::new(f("reasoning… ({n} characters)", &[("n", &count)])).shade(Shade::Muted).show(ui);
        });
        let skip = l.reasoning.chars().count().saturating_sub(REASONING_TAIL);
        let tail: String = l.reasoning.chars().skip(skip).collect();
        Text::new(tail).shade(Shade::Muted).role(TypeRole::Caption).show(ui);
        return;
    }
    ui.horizontal(|ui| {
        Spinner::new().show(ui);
        let mut label = match &l.phase {
            Some((p, Some(n))) => format!("{} – {n}", t(p.label())),
            Some((p, None)) => t(p.label()).to_string(),
            None => t("waiting").to_string(),
        };
        if l.waited > 0 {
            label.push(' ');
            label.push_str(&f("({n} s)", &[("n", &l.waited.to_string())]));
        }
        Text::new(label).shade(Shade::Muted).show(ui);
    });
}

/// Die Denkschritte einer Nachricht, eingeklappt. `index` unterscheidet die Nachrichten.
fn reasoning(ui: &mut Ui, index: usize, text: &str) {
    if text.is_empty() {
        return;
    }
    let id = ui.make_persistent_id(("reasoning", index));
    let mut open = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(false);
    ui.horizontal(|ui| {
        ui.push_id(id, |ui| Disclosure::new(Bind::bound(&mut open)).label(t("Reasoning")).show(ui));
        Text::new(t("Reasoning")).shade(Shade::Muted).show(ui);
    });
    ui.data_mut(|d| d.insert_temp(id, open));
    if open {
        Text::new(text.to_string()).shade(Shade::Muted).show(ui);
    }
}

/// Eine gespeicherte Nachricht. `true`, wenn „Erneut fragen“ geklickt wurde.
fn message(ui: &mut Ui, index: usize, m: &StoredMessage, offer_again: bool) -> bool {
    gap(ui, Gap::Stack);
    Text::new(who(m.role)).role(TypeRole::SectionCaption).show(ui);
    reasoning(ui, index, &m.reasoning);
    if !m.text.is_empty() {
        ui.push_id(("message", index), |ui| SelectableText::new(who(m.role), &m.text).multiline().sizing(Sizing::FillWidth).show(ui));
    }
    if let Some(e) = &m.error {
        Notice::new(Tone::Bad, e.clone()).show(ui);
    }
    let incomplete = m.state != MessageState::Complete;
    if incomplete {
        Notice::new(Tone::Warn, t("This answer was interrupted and is incomplete. It is not sent to the model again.")).show(ui);
    }
    if let Some(metrics) = &m.metrics {
        Text::new(metrics_line(metrics)).shade(Shade::Muted).role(TypeRole::Caption).show(ui);
    }
    offer_again && m.role == Role::Assistant && (incomplete || m.error.is_some()) && button(ui, t("Ask again"))
}

fn seconds(ms: f64) -> String {
    format!("{:.1}", ms / 1000.0)
}

fn metrics_line(m: &Metrics) -> String {
    let mut parts = Vec::new();
    if let Some(v) = m.tokens_per_second.get() {
        parts.push(f("{n} tokens/s", &[("n", &format!("{v:.1}"))]));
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
