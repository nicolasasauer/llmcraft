//! Chat: Verlauf, Eingabe, Phasen des Sendevorgangs, Denkschritte und
//! Messwerte; rechts der Inspector mit den Einstellungen.

use crate::app::{button, muted, primary, rows, Core};
use crate::state::Shared;
use craft::theme::variant::Tone;
use craft::ui::contract::{Bind, Entry, FieldLayout, Gap, LeastWidth, Pad, Props as _, Scroll, Show as _, ShowContainer as _, Sizing};
use craft::ui::display::{Shade, Spinner, Text};
use craft::ui::form::{Field, FieldGroup};
use craft::ui::layout_components::{Row, Stack};
use craft::ui::sections::{Panel, Section};
use craft::ui::style::SurfaceKind;
use craft::ui::text::SelectableText;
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
        Row::new().fill().pad(Pad::Regular).gap(Gap::Section).show(ui, |ui, _| {
            self.chat(ui);
            self.inspector(ui);
        });
    }

    fn chat(&mut self, ui: &mut Ui) {
        if self.model.is_empty() {
            Panel::new("Chat").framed().pad(Pad::Page).show(ui, |ui, _| {
                rows(ui, |ui| {
                    Text::new("Noch kein Modell gewählt").role(craft::theme::TypeRole::Heading).show(ui);
                    muted(ui, "Oben ein Modell wählen oder in der Bibliothek bei einem Modell auf „Chatten“ klicken.");
                });
            });
            return;
        }
        let busy = self.turn.is_some();
        let can_send = !self.input.trim().is_empty();
        let mut act = None;
        {
            let Workbench { input, messages, turn, .. } = self;
            let act = &mut act;
            // Der Verlauf rollt und bleibt am Ende; die Eingabe steht fest darunter.
            Stack::new()
                .fill()
                .surface(SurfaceKind::Panel)
                .pad(Pad::Roomy)
                .scroll(Scroll::vertical().anchored_end())
                .footer(|ui, _| {
                    Row::new().fill_width().gap(Gap::Item).show(ui, |ui, _| {
                        let out = TextField::new("Nachricht", Bind::bound(&mut *input))
                            .placeholder("Nachricht an das Modell")
                            .sizing(Sizing::FillWidth)
                            .show(ui);
                        if out.submitted {
                            *act = Some(Act::Send);
                        }
                        if busy {
                            if button(ui, "Stopp") {
                                *act = Some(Act::Stop);
                            }
                        } else if primary(ui, "Senden", can_send) {
                            *act = Some(Act::Send);
                        }
                        if button(ui, "Neuer Chat") {
                            *act = Some(Act::Clear);
                        }
                    });
                })
                .footer_rule()
                .show(ui, |ui, _| {
                    Stack::new().fill_width().gap(Gap::Section).show(ui, |ui, _| {
                        if messages.is_empty() && turn.is_none() {
                            muted(ui, "Schreib unten die erste Nachricht.");
                        }
                        for (i, m) in messages.iter().enumerate() {
                            message(ui, i, m.role, &m.text, &m.reasoning, m.metrics.as_ref(), m.error.as_deref());
                        }
                        if let Some((turn, _)) = turn {
                            let t = turn.get();
                            if !t.text.is_empty() {
                                message(ui, messages.len(), Role::Assistant, &t.text, &t.reasoning, None, None);
                            } else {
                                waiting(ui, &t);
                            }
                        }
                    });
                });
        }
        match act {
            Some(Act::Send) if !busy && can_send => self.send(),
            Some(Act::Stop) => self.stop(),
            Some(Act::Clear) => {
                self.stop();
                self.messages.clear();
            }
            _ => {}
        }
    }

    fn inspector(&mut self, ui: &mut Ui) {
        let ctx_entries: Vec<Entry<u32>> = CONTEXTS
            .iter()
            .map(|&c| Entry::new(c, if c == 0 { "Vorgabe".to_string() } else { format!("{} Tokens", crate::library::tokens(c as u64)) }))
            .collect();
        let gpu_entries = [Entry::new(GpuMode::Auto, "automatisch"), Entry::new(GpuMode::Max, "alles auf die GPU"), Entry::new(GpuMode::Off, "nur CPU")];
        let think_entries = [Entry::new(Think::Auto, "je nach Modell"), Entry::new(Think::On, "an"), Entry::new(Think::Off, "aus")];
        Panel::new("Einstellungen").titled().framed().pad(Pad::Roomy).sizing(Sizing::FillHeight).show(ui, |ui, _| {
            Stack::new().least_width(LeastWidth::Dialog).gap(Gap::Section).show(ui, |ui, _| {
                FieldGroup::new("Einstellungen").gap(Gap::Stack).show(ui, |ui, _| {
                    Field::new("System-Prompt").layout(FieldLayout::Above).show(ui, |ui, _| {
                        TextField::new("System-Prompt", Bind::bound(&mut self.system_prompt))
                            .lines(4)
                            .placeholder("optional")
                            .sizing(Sizing::FillWidth)
                            .show(ui);
                    });
                    Field::new(format!("Temperatur: {:.2}", self.temperature)).id_salt("temperature").layout(FieldLayout::Above).show(ui, |ui, _| {
                        Slider::new(Bind::bound(&mut self.temperature), 0.0..=2.0).sizing(Sizing::FillWidth).show(ui);
                    });
                    self.sampling_controls(ui);
                    Field::new("Kontext").layout(FieldLayout::Above).show(ui, |ui, _| {
                        Select::new("Kontext", Bind::bound(&mut self.ctx_len), &ctx_entries).sizing(Sizing::FillWidth).show(ui);
                    });
                    Field::new("GPU").layout(FieldLayout::Above).show(ui, |ui, _| {
                        Select::new("GPU", Bind::bound(&mut self.gpu), &gpu_entries).sizing(Sizing::FillWidth).show(ui);
                    });
                    Field::new("Denkschritte").layout(FieldLayout::Above).show(ui, |ui, _| {
                        Select::new("Denkschritte", Bind::bound(&mut self.think), &think_entries).sizing(Sizing::FillWidth).show(ui);
                    });
                });
                if self.model.starts_with("lmstudio/") && (self.ctx_len != 0 || self.gpu != GpuMode::Auto) {
                    Notice::new(Tone::Warn, "LM Studio übernimmt Kontext und GPU nur beim Laden; die Anfrage wird abgelehnt.").show(ui);
                }
                if self.model.starts_with("llmcraft/") && self.gpu == GpuMode::Max {
                    Notice::new(Tone::Info, "Die eigene Engine rechnet derzeit auf der CPU.").show(ui);
                }
            });
        });
    }

    /// top-p, top-k, min-p und Wiederholungsstrafe; eingeklappt hinter „Vorgabe des Backends“.
    /// Die Felder gehören in die Feldgruppe der Einstellungen.
    fn sampling_controls(&mut self, ui: &mut Ui) {
        let entries = [Entry::new(false, "Vorgabe des Backends"), Entry::new(true, "eigene Werte")];
        Field::new("Sampling").layout(FieldLayout::Above).show(ui, |ui, _| {
            Select::new("Sampling", Bind::bound(&mut self.custom_sampling), &entries).sizing(Sizing::FillWidth).show(ui);
        });
        if !self.custom_sampling {
            return;
        }
        let lmstudio = self.model.starts_with("lmstudio/");
        Field::new(format!("top-p: {:.2}", self.top_p)).id_salt("top-p").layout(FieldLayout::Above).show(ui, |ui, _| {
            Slider::new(Bind::bound(&mut self.top_p), 0.0..=1.0).step(0.01).sizing(Sizing::FillWidth).show(ui);
        });
        let top_k = if self.top_k == 0.0 { "top-k: aus".to_string() } else { format!("top-k: {}", self.top_k as u32) };
        Field::new(top_k).id_salt("top-k").layout(FieldLayout::Above).show(ui, |ui, _| {
            Slider::new(Bind::bound(&mut self.top_k), 0.0..=200.0).step(1.0).sizing(Sizing::FillWidth).show(ui);
        });
        if !lmstudio {
            Field::new(format!("min-p: {:.2}", self.min_p)).id_salt("min-p").layout(FieldLayout::Above).show(ui, |ui, _| {
                Slider::new(Bind::bound(&mut self.min_p), 0.0..=0.5).step(0.01).sizing(Sizing::FillWidth).show(ui);
            });
        }
        let penalty =
            if self.repeat_penalty == 1.0 { "Wiederholungsstrafe: aus".to_string() } else { format!("Wiederholungsstrafe: {:.2}", self.repeat_penalty) };
        Field::new(penalty).id_salt("repeat-penalty").layout(FieldLayout::Above).show(ui, |ui, _| {
            Slider::new(Bind::bound(&mut self.repeat_penalty), 0.5..=2.0).step(0.01).sizing(Sizing::FillWidth).show(ui);
        });
        if !lmstudio {
            Field::new(format!("Strafe gilt für die letzten {} Tokens", self.repeat_last_n as u32)).id_salt("repeat-last-n").layout(FieldLayout::Above).show(
                ui,
                |ui, _| {
                    Slider::new(Bind::bound(&mut self.repeat_last_n), 0.0..=512.0).step(8.0).sizing(Sizing::FillWidth).show(ui);
                },
            );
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

/// Was die Eingabezeile ausgelöst hat.
enum Act {
    Send,
    Stop,
    Clear,
}

/// Der Stand, solange noch kein Antworttext da ist: Phase oder Denkschritte.
fn waiting(ui: &mut Ui, t: &Turn) {
    Stack::new().fill_width().gap(Gap::Tight).id_salt("waiting").show(ui, |ui, _| {
        Text::new("Modell").role(craft::theme::TypeRole::SectionCaption).shade(Shade::Muted).show(ui);
        let label = if !t.reasoning.is_empty() {
            format!("denkt … ({} Zeichen)", t.reasoning.chars().count())
        } else {
            let label = match &t.phase {
                Some((p, Some(n))) => format!("{} – {n}", p.label()),
                Some((p, None)) => p.label().to_string(),
                None => "wartet".into(),
            };
            let waited = if t.waited > 0 { format!(" ({} s)", t.waited) } else { String::new() };
            format!("{label}{waited}")
        };
        Row::new().gap(Gap::Item).show(ui, |ui, _| {
            Spinner::new().show(ui);
            muted(ui, label.clone());
        });
        if !t.reasoning.is_empty() {
            // Das Ende der Denkschritte zeigen, damit man sieht, dass es vorangeht.
            let chars: Vec<char> = t.reasoning.chars().collect();
            let tail: String = chars[chars.len().saturating_sub(400)..].iter().collect();
            Text::new(tail).shade(Shade::Muted).role(craft::theme::TypeRole::Caption).show(ui);
        }
    });
}

fn message(ui: &mut Ui, index: usize, role: Role, text: &str, reasoning: &str, metrics: Option<&Metrics>, error: Option<&str>) {
    let who = match role {
        Role::User => "Du",
        Role::Assistant => "Modell",
        Role::System => "System",
        Role::Tool => "Tool",
    };
    // Die eigene Nachricht steht auf einer abgesetzten Fläche, die Antwort frei.
    let mut bubble = Stack::new().fill_width().gap(Gap::Tight).id_salt(("message", index));
    if role == Role::User {
        bubble = bubble.surface(SurfaceKind::Sunken).pad(Pad::Regular);
    }
    bubble.show(ui, |ui, _| {
        Text::new(who).role(craft::theme::TypeRole::SectionCaption).shade(Shade::Muted).show(ui);
        if !reasoning.is_empty() {
            Section::new("Denkschritte").initially_open(false).show(ui, |ui, _| {
                Text::new(reasoning.to_string()).shade(Shade::Muted).show(ui);
            });
        }
        if !text.is_empty() {
            SelectableText::new(who, text).multiline().show(ui);
        }
        if let Some(e) = error {
            Notice::new(Tone::Bad, e.to_string()).show(ui);
        }
        if let Some(m) = metrics {
            Text::new(metrics_line(m)).shade(Shade::Faint).role(craft::theme::TypeRole::Caption).show(ui);
        }
    });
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
