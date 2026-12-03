//! Chat: oben das Modell und sein Stand, in der Mitte der Verlauf in einer
//! lesbaren Spalte, unten die Eingabe. Die Einstellungen klappen rechts auf.

use crate::app::{muted, soft, Core};
use crate::state::Shared;
use craft::behavior::{ColumnWidth, IconId};
use craft::theme::variant::{Tone, Variant};
use craft::theme::TypeRole;
use craft::ui::buttons::{Button, IconButton, ToggleButton};
use craft::ui::contract::{
    Bind, Entry, FieldLayout, Gap, LeastWidth, Pad, Props as _, RowAlign, Scroll, Show as _, ShowContainer as _, Sizing, WrapWidth,
};
use craft::ui::display::{Badge, Shade, Spinner, Text};
use craft::ui::form::{Field, FieldGroup};
use craft::ui::layout::empty_cell;
use craft::ui::layout_components::{Grid, Row, Stack};
use craft::ui::notices::Notice;
use craft::ui::pickers::Select;
use craft::ui::primitives::SubmitKey;
use craft::ui::sections::{Panel, Section};
use craft::ui::style::SurfaceKind;
use craft::ui::text::{SelectableText, TextField};
use craft::ui::value_drag::Slider;
use egui::Ui;
use futures_util::StreamExt;
use llmc_core::{ChatMessage, ChatRequest, Event, GpuMode, LoadOptions, Metrics, Phase, Role, Sampling};
use llmc_engine::ModelState;
use std::cell::Cell;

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
    /// Die Einstellungen stehen rechts neben dem Verlauf.
    show_settings: bool,
    /// Der leere Chat bittet darum, die Modelle zu zeigen.
    open_library: bool,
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

/// Der Verlauf und die Eingabe stehen in einer Spalte in der Mitte; in einem
/// schmalen Fenster nimmt sie die ganze Breite.
const COLUMN: [ColumnWidth; 3] = [ColumnWidth::fill(1.0), ColumnWidth::Fixed(760.0), ColumnWidth::fill(1.0)];

fn column(ui: &mut Ui, salt: &'static str, mut add: impl FnMut(&mut Ui)) {
    Grid::new(&COLUMN).fill_width().id_salt(salt).show(ui, |ui, _| {
        empty_cell(ui);
        Stack::new().fill_width().gap(Gap::Section).show(ui, |ui, _| add(ui));
        empty_cell(ui);
    });
}

/// Was die Oberfläche in diesem Bild ausgelöst hat.
enum Act {
    Send,
    Stop,
    Clear,
    Regenerate,
    Pick(String),
    OpenLibrary,
}

impl Workbench {
    pub fn new(core: Core) -> Self {
        Workbench {
            core,
            model: String::new(),
            messages: Vec::new(),
            input: String::new(),
            turn: None,
            show_settings: false,
            open_library: false,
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
            self.stop();
            self.model = full_name;
            self.messages.clear();
        }
    }

    /// Ob der leere Chat um die Modelle gebeten hat; die Bitte gilt einmal.
    pub fn take_open_library(&mut self) -> bool {
        std::mem::take(&mut self.open_library)
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        self.collect_finished_turn();
        Row::new().fill().pad(Pad::Regular).gap(Gap::Section).show(ui, |ui, _| {
            self.chat(ui);
            if self.show_settings {
                self.inspector(ui);
            }
        });
    }

    fn chat(&mut self, ui: &mut Ui) {
        let busy = self.turn.is_some();
        let can_send = !self.model.is_empty() && !self.input.trim().is_empty();
        let models = self.core.models.get();
        let list = models.ready();
        let mut entries: Vec<Entry<String>> = vec![Entry::new(String::new(), "Modell wählen …")];
        if let Some(list) = list {
            entries.extend(list.models.iter().map(|m| Entry::new(m.full_name(), m.full_name())));
        }
        let current = list.and_then(|l| l.models.iter().find(|m| m.full_name() == self.model));
        let loaded = current.is_some_and(|m| m.state == ModelState::Loaded);
        // Für den leeren Chat: geladene Modelle zuerst, Embedding-Modelle antworten nicht.
        let mut picks: Vec<(String, bool)> = list
            .map(|l| l.models.iter().filter(|m| m.embedding.get() != Some(&true)).map(|m| (m.full_name(), m.state == ModelState::Loaded)).collect())
            .unwrap_or_default();
        picks.sort_by_key(|(_, loaded)| !loaded);
        picks.truncate(4);
        let speed = self.messages.iter().rev().find_map(|m| m.metrics.as_ref()?.tokens_per_second.get().map(|t| format!("{t:.1} Tokens/s")));
        let before = self.model.clone();
        let act: Cell<Option<Act>> = Cell::new(None);
        {
            let Workbench { input, messages, turn, model, show_settings, .. } = self;
            let (act, no_model, ready) = (&act, model.is_empty(), list.is_some());
            Stack::new()
                .fill()
                .gap(Gap::Section)
                .scroll(Scroll::vertical().anchored_end())
                .header(|ui, _| {
                    Row::new().fill_width().gap(Gap::Item).show(ui, |ui, _| {
                        Stack::new().fill_width().show(ui, |ui, _| {
                            Row::new().gap(Gap::Item).show(ui, |ui, _| {
                                if ready {
                                    Select::new("Modell", Bind::bound(&mut *model), &entries).show(ui);
                                } else {
                                    Spinner::new().show(ui);
                                    muted(ui, "Modelle werden gelesen …");
                                }
                                if loaded {
                                    Badge::new("geladen").variant(soft(Tone::Good)).tooltip("Das Modell liegt im Speicher und antwortet sofort.").show(ui);
                                }
                                if let Some(speed) = &speed {
                                    muted(ui, speed.clone());
                                }
                            });
                        });
                        if IconButton::new(IconId::new("plus")).label("Neuer Chat").tooltip("Neuer Chat").show(ui).clicks > 0 {
                            act.set(Some(Act::Clear));
                        }
                        ToggleButton::new("Einstellungen", Bind::bound(&mut *show_settings))
                            .icon(IconId::new("adjustments"))
                            .icon_only()
                            .tooltip("Einstellungen")
                            .show(ui);
                    });
                })
                .footer(|ui, _| {
                    column(ui, "composer", |ui| {
                        Stack::new().fill_width().surface(SurfaceKind::Panel).pad(Pad::Regular).gap(Gap::Tight).show(ui, |ui, _| {
                            let out = TextField::new("Nachricht", Bind::bound(&mut *input))
                                .placeholder("Nachricht an das Modell")
                                .lines(2)
                                .max_lines(8)
                                .wraps()
                                .submits()
                                .submit_key(SubmitKey::Enter)
                                .sizing(Sizing::FillWidth)
                                .show(ui);
                            if out.submitted {
                                act.set(Some(Act::Send));
                            }
                            Row::new().fill_width().gap(Gap::Item).show(ui, |ui, _| {
                                Stack::new().fill_width().show(ui, |ui, _| {
                                    Text::new("Enter sendet · Umschalt+Enter neue Zeile").role(TypeRole::Caption).shade(Shade::Faint).show(ui);
                                });
                                if busy {
                                    if Button::new("Stopp").icon(IconId::new("square")).show(ui).clicks > 0 {
                                        act.set(Some(Act::Stop));
                                    }
                                } else if Button::new("Senden").icon(IconId::new("arrow_up")).variant(Variant::PRIMARY).enabled(can_send).show(ui).clicks > 0 {
                                    act.set(Some(Act::Send));
                                }
                            });
                        });
                    });
                })
                .show(ui, |ui, _| {
                    column(ui, "verlauf", |ui| {
                        if no_model {
                            welcome(ui, ready, &picks, act);
                        } else if messages.is_empty() && turn.is_none() {
                            Stack::new().fill_width().pad(Pad::Page).gap(Gap::Tight).show(ui, |ui, _| {
                                Text::new("Bereit").role(TypeRole::Heading).show(ui);
                                muted(ui, "Schreib unten die erste Nachricht.");
                            });
                        }
                        let last = messages.len().saturating_sub(1);
                        for (i, m) in messages.iter().enumerate() {
                            let actions = if i == last && !busy { Actions::CopyAndRegenerate } else { Actions::Copy };
                            message(ui, i, m.role, &m.text, &m.reasoning, m.metrics.as_ref(), m.error.as_deref(), actions, act);
                        }
                        if let Some((turn, _)) = turn {
                            let t = turn.get();
                            if !t.text.is_empty() {
                                message(ui, messages.len(), Role::Assistant, &t.text, &t.reasoning, None, None, Actions::None, act);
                            } else {
                                waiting(ui, &t);
                            }
                        }
                    });
                });
        }
        if self.model != before {
            let picked = std::mem::replace(&mut self.model, before);
            self.select_model(picked);
        }
        match act.take() {
            Some(Act::Send) if !busy && can_send => self.send(),
            Some(Act::Stop) => self.stop(),
            Some(Act::Clear) => {
                self.stop();
                self.messages.clear();
            }
            Some(Act::Regenerate) if !busy => self.regenerate(),
            Some(Act::Pick(model)) => self.select_model(model),
            Some(Act::OpenLibrary) => self.open_library = true,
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
            // Das Modell ist jetzt geladen; die Liste soll es zeigen.
            self.core.refresh_models();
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
        let text = std::mem::take(&mut self.input);
        self.messages.push(Msg { role: Role::User, text: text.trim().to_string(), reasoning: String::new(), metrics: None, error: None });
        self.start_turn();
    }

    /// Verwirft die letzte Antwort und fragt mit demselben Verlauf noch einmal.
    fn regenerate(&mut self) {
        if self.messages.last().is_some_and(|m| m.role == Role::Assistant) {
            self.messages.pop();
        }
        if self.messages.last().is_some_and(|m| m.role == Role::User) {
            self.start_turn();
        }
    }

    /// Schickt den Verlauf an das Modell; die Antwort läuft im Hintergrund ein.
    fn start_turn(&mut self) {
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

/// Der leere Chat ohne Modell: sagt, was als Nächstes zu tun ist.
fn welcome(ui: &mut Ui, ready: bool, picks: &[(String, bool)], act: &Cell<Option<Act>>) {
    Stack::new().fill_width().pad(Pad::Page).gap(Gap::Stack).show(ui, |ui, _| {
        Text::new("Womit möchtest du chatten?").role(TypeRole::Title).show(ui);
        if !ready {
            Row::new().gap(Gap::Item).show(ui, |ui, _| {
                Spinner::new().show(ui);
                muted(ui, "Modelle werden gelesen …");
            });
            return;
        }
        if picks.is_empty() {
            muted(ui, "Auf diesem Rechner liegt noch kein Modell. Unter „Modelle“ findest du welche bei Hugging Face.");
        } else {
            muted(ui, "Wähle ein Modell; geladene antworten sofort.");
            for (name, loaded) in picks {
                let detail = if *loaded { "geladen" } else { "wird beim ersten Senden geladen" };
                let clicked = Button::new(name.clone())
                    .icon(IconId::new("sparkles"))
                    .detail(detail)
                    .align(craft::ui::primitives::HAlign::Start)
                    .sizing(Sizing::FillWidth)
                    .id_salt(name.as_str())
                    .show(ui)
                    .clicks
                    > 0;
                if clicked {
                    act.set(Some(Act::Pick(name.clone())));
                }
            }
        }
        Row::new().show(ui, |ui, _| {
            if Button::new("Alle Modelle ansehen").icon(IconId::new("layers")).variant(Variant::GHOST).show(ui).clicks > 0 {
                act.set(Some(Act::OpenLibrary));
            }
        });
    });
}

/// Der Stand, solange noch kein Antworttext da ist: Phase oder Denkschritte.
fn waiting(ui: &mut Ui, t: &Turn) {
    Stack::new().fill_width().gap(Gap::Tight).id_salt("waiting").show(ui, |ui, _| {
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
            Text::new(tail).shade(Shade::Muted).role(TypeRole::Caption).show(ui);
        }
    });
}

/// Welche Knöpfe unter einer Antwort stehen.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Actions {
    None,
    Copy,
    CopyAndRegenerate,
}

#[allow(clippy::too_many_arguments)]
fn message(
    ui: &mut Ui,
    index: usize,
    role: Role,
    text: &str,
    reasoning: &str,
    metrics: Option<&Metrics>,
    error: Option<&str>,
    actions: Actions,
    act: &Cell<Option<Act>>,
) {
    if role == Role::User {
        // Die eigene Nachricht: als Blase. Eine kurze steht rechts, so breit wie
        // ihr Text; eine lange nimmt die Spalte und bricht in ihr um.
        let long = text.chars().count() > 40 || text.contains('\n');
        Row::new().fill_width().align(RowAlign::End).id_salt(("message", index)).show(ui, |ui, _| {
            let mut bubble = Stack::new().surface(SurfaceKind::Sunken).pad(Pad::Regular);
            bubble = if long { bubble.fill_width() } else { bubble.wrap_width(WrapWidth::Dialog) };
            bubble.show(ui, |ui, _| {
                SelectableText::new("Du", text).multiline().show(ui);
            });
        });
        return;
    }
    Stack::new().fill_width().gap(Gap::Stack).id_salt(("message", index)).show(ui, |ui, _| {
        if !reasoning.is_empty() {
            Section::new("Denkschritte").initially_open(false).show(ui, |ui, _| {
                Text::new(reasoning.to_string()).shade(Shade::Muted).show(ui);
            });
        }
        if !text.is_empty() {
            crate::markdown::show(ui, "antwort", text);
        }
        if let Some(e) = error {
            Notice::new(Tone::Bad, e.to_string()).show(ui);
        }
        if actions == Actions::None {
            return;
        }
        Row::new().fill_width().gap(Gap::Tight).show(ui, |ui, _| {
            if !text.is_empty() && IconButton::new(IconId::new("copy")).label("Kopieren").tooltip("Antwort kopieren").show(ui).clicks > 0 {
                ui.ctx().copy_text(text.to_string());
            }
            if actions == Actions::CopyAndRegenerate
                && IconButton::new(IconId::new("refresh")).label("Neu erzeugen").tooltip("Antwort neu erzeugen").show(ui).clicks > 0
            {
                act.set(Some(Act::Regenerate));
            }
            if let Some(m) = metrics {
                Text::new(metrics_line(m)).shade(Shade::Faint).role(TypeRole::Caption).show(ui);
            }
        });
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
