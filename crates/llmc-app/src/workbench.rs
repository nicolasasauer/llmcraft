//! Chat: Verlauf, Eingabe, Phasen des Sendevorgangs, Denkschritte und
//! Messwerte; rechts der Inspector mit den Einstellungen.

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
use llmc_core::{ChatMessage, ChatRequest, Event, GpuMode, LoadOptions, Metrics, Phase, Role, Sampling};

#[derive(Clone, Default)]
struct Turn {
    phase: Option<(Phase, Option<String>)>,
    waited: u32,
    text: String,
    reasoning: String,
    metrics: Option<Metrics>,
    error: Option<String>,
    done: bool,
}

struct Msg {
    role: Role,
    text: String,
    reasoning: String,
    metrics: Option<Metrics>,
    error: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Think {
    Auto,
    On,
    Off,
}

pub struct Workbench {
    core: Core,
    model: String,
    messages: Vec<Msg>,
    input: String,
    turn: Option<(Shared<Turn>, tokio::task::JoinHandle<()>)>,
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
        Workbench {
            core,
            model: String::new(),
            messages: Vec::new(),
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
        }
    }

    pub fn select_model(&mut self, full_name: String) {
        if self.model != full_name {
            self.model = full_name;
            self.messages.clear();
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
            self.messages.clear();
        }
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        self.collect_finished_turn();
        let full = ui.available_size();
        let inspector_w = 280.0;
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(
                egui::vec2((full.x - inspector_w - 24.0).max(200.0), full.y),
                egui::Layout::top_down(egui::Align::Min),
                |ui| self.chat(ui),
            );
            ui.separator();
            ui.allocate_ui_with_layout(egui::vec2(inspector_w, full.y), egui::Layout::top_down(egui::Align::Min), |ui| self.inspector(ui));
        });
    }

    fn chat(&mut self, ui: &mut Ui) {
        if self.model.is_empty() {
            Notice::new(Tone::Info, "Oben ein Modell wählen oder in der Bibliothek auf „Chatten“ klicken.").show(ui);
            return;
        }
        let input_h = 72.0;
        egui::ScrollArea::vertical()
            .id_salt("chat")
            .stick_to_bottom(true)
            .auto_shrink([false, false])
            .max_height((ui.available_height() - input_h).max(80.0))
            .show(ui, |ui| {
                for m in &self.messages {
                    message(ui, m.role, &m.text, &m.reasoning, m.metrics.as_ref(), m.error.as_deref());
                }
                if let Some((turn, _)) = &self.turn {
                    let t = turn.get();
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
            if button(ui, "Neuer Chat") {
                self.stop();
                self.messages.clear();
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
            self.messages.push(Msg {
                role: Role::Assistant,
                text: t.text,
                reasoning: t.reasoning,
                metrics: None,
                error: Some("abgebrochen".into()),
            });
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
        let text = std::mem::take(&mut self.input);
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
            sampling: self.sampling(),
            load: LoadOptions { context_length: (self.ctx_len > 0).then_some(self.ctx_len), gpu: self.gpu, keep_alive: None },
            think: match self.think {
                Think::Auto => None,
                Think::On => Some(true),
                Think::Off => Some(false),
            },
            tools: Vec::new(),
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
                    // Die Werkbank schickt (noch) keine Tools mit.
                    Event::ToolCall { .. } | Event::ToolResult { .. } | Event::ApprovalNeeded { .. } => {}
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

fn message(ui: &mut Ui, role: Role, text: &str, reasoning: &str, metrics: Option<&Metrics>, error: Option<&str>) {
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
    if let Some(e) = error {
        Notice::new(Tone::Bad, e.to_string()).show(ui);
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
