//! Chat: links die gespeicherten Chats, in der Mitte oben das Modell und sein
//! Stand, darunter der Verlauf in einer lesbaren Spalte und die Eingabe. Die
//! Einstellungen klappen rechts auf.
//!
//! Die Datenbank ist die Wahrheit (`llmc-store`): Die Frage wird gespeichert,
//! bevor die Anfrage rausgeht, die Antwort während des Streams fortgeschrieben.
//! Der Verlauf wird nach jeder Antwort aus der Datenbank neu gelesen.

use crate::app::{muted, soft, Core};
use crate::state::Shared;
use craft::behavior::{ColumnWidth, IconId};
use craft::theme::variant::{Emphasis, Tone, Variant};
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
use craft::ui::primitives::{HAlign, SubmitKey};
use craft::ui::sections::{Panel, Section};
use craft::ui::style::SurfaceKind;
use craft::ui::text::{SelectableText, TextField};
use craft::ui::value_drag::Slider;
use egui::Ui;
use futures_util::StreamExt;
use llmc_core::{ChatRequest, Event, GpuMode, LoadOptions, Metrics, Phase, Role, Sampling};
use llmc_engine::{ModelEntry, ModelState};
use llmc_store::{AnswerWriter, ChatId, ChatSummary, MessageId, RequestSettings, Status, Store, StoredMessage};
use std::cell::Cell;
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
    /// Die Liste der gespeicherten Chats steht links neben dem Verlauf.
    show_chats: bool,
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
    NewChat,
    Regenerate(MessageId),
    Pick(String),
    OpenLibrary,
    OpenChat(ChatId),
    AskDelete(ChatId),
    Delete(ChatId),
    KeepChat,
}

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
            show_chats: true,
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

    /// Ob der leere Chat um die Modelle gebeten hat; die Bitte gilt einmal.
    pub fn take_open_library(&mut self) -> bool {
        std::mem::take(&mut self.open_library)
    }

    /// Die gespeicherten Chats, der jüngste zuerst.
    pub fn chats(&self) -> &[ChatSummary] {
        &self.chats
    }

    /// Öffnet einen gespeicherten Chat, etwa von der Startseite aus.
    pub fn show_chat(&mut self, id: ChatId) {
        if self.chat != Some(id) {
            self.open_chat(id);
        }
    }

    /// Beginnt einen neuen Chat mit dem zuletzt gewählten Modell.
    pub fn start_new_chat(&mut self) {
        self.new_chat();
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

    pub fn ui(&mut self, ui: &mut Ui) {
        self.collect_finished_turn();
        let act: Cell<Option<Act>> = Cell::new(None);
        Row::new().fill().pad(Pad::Regular).gap(Gap::Section).show(ui, |ui, _| {
            if self.show_chats {
                self.chat_list(ui, &act);
            }
            self.chat(ui, &act);
            if self.show_settings {
                self.inspector(ui);
            }
        });
        let busy = self.turn.is_some();
        match act.take() {
            Some(Act::Send) if !busy && !self.model.is_empty() && !self.input.trim().is_empty() => self.send(),
            Some(Act::Stop) => self.stop(),
            Some(Act::NewChat) => self.new_chat(),
            Some(Act::Regenerate(answer)) if !busy => self.regenerate(answer),
            Some(Act::Pick(model)) => self.select_model(model),
            Some(Act::OpenLibrary) => self.open_library = true,
            Some(Act::OpenChat(id)) if self.chat != Some(id) => self.open_chat(id),
            Some(Act::AskDelete(id)) => self.confirm_delete = Some(id),
            Some(Act::Delete(id)) => {
                self.confirm_delete = None;
                self.delete_chat(id);
            }
            Some(Act::KeepChat) => self.confirm_delete = None,
            _ => {}
        }
    }

    /// Links: die gespeicherten Chats, der jüngste oben.
    fn chat_list(&self, ui: &mut Ui, act: &Cell<Option<Act>>) {
        let busy = self.turn.is_some();
        Stack::new()
            .sizing(Sizing::FillHeight)
            .surface(SurfaceKind::Panel)
            .pad(Pad::Regular)
            .gap(Gap::Tight)
            .least_width(LeastWidth::SideMenu)
            .scroll(Scroll::vertical())
            .header(|ui, _| {
                if Button::new("Neuer Chat").icon(IconId::new("plus")).sizing(Sizing::FillWidth).show(ui).clicks > 0 {
                    act.set(Some(Act::NewChat));
                }
            })
            .show(ui, |ui, _| {
                if self.chats.is_empty() {
                    muted(ui, "Noch keine Chats.");
                }
                for c in &self.chats {
                    let selected = self.chat == Some(c.id);
                    if self.confirm_delete == Some(c.id) {
                        Stack::new().fill_width().surface(SurfaceKind::Sunken).pad(Pad::Regular).gap(Gap::Tight).id_salt(("confirm", c.id)).show(ui, |ui, _| {
                            Text::new(format!("„{}“ löschen?", short(&c.title, 24))).show(ui);
                            Row::new().gap(Gap::Item).show(ui, |ui, _| {
                                if Button::new("Löschen").variant(Variant::DANGER).show(ui).clicks > 0 {
                                    act.set(Some(Act::Delete(c.id)));
                                }
                                if Button::new("Behalten").show(ui).clicks > 0 {
                                    act.set(Some(Act::KeepChat));
                                }
                            });
                        });
                        continue;
                    }
                    let title = if c.title.is_empty() { "(leer)".to_string() } else { short(&c.title, 26) };
                    Row::new().fill_width().gap(Gap::Tight).id_salt(("chat", c.id)).show(ui, |ui, _| {
                        let open = Button::new(title.clone())
                            .detail(short(&c.model, 30))
                            .variant(if selected { Variant::look(Emphasis::Filled, Tone::Neutral) } else { Variant::GHOST })
                            .align(HAlign::Start)
                            .tooltip(c.title.clone())
                            .sizing(Sizing::FillWidth)
                            .show(ui)
                            .clicks
                            > 0;
                        if open {
                            act.set(Some(Act::OpenChat(c.id)));
                        }
                        if selected && !busy && IconButton::new(IconId::new("trash")).label("Chat löschen").tooltip("Chat löschen").show(ui).clicks > 0 {
                            act.set(Some(Act::AskDelete(c.id)));
                        }
                    });
                }
            });
    }

    fn chat(&mut self, ui: &mut Ui, act: &Cell<Option<Act>>) {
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
        {
            let Workbench { input, messages, turn, model, show_settings, show_chats, store_problem, notice, .. } = self;
            let (no_model, ready) = (model.is_empty(), list.is_some());
            Stack::new()
                .fill()
                .gap(Gap::Section)
                .scroll(Scroll::vertical().anchored_end())
                .header(|ui, _| {
                    Row::new().fill_width().gap(Gap::Item).show(ui, |ui, _| {
                        ToggleButton::new("Chats", Bind::bound(&mut *show_chats)).icon(IconId::new("panel_left")).icon_only().tooltip("Gespeicherte Chats").show(ui);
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
                            act.set(Some(Act::NewChat));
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
                        if let Some(p) = store_problem.as_ref() {
                            Notice::new(Tone::Warn, p.clone()).show(ui);
                        }
                        if let Some(n) = notice.as_ref() {
                            Notice::new(Tone::Bad, n.clone()).show(ui);
                        }
                        if no_model {
                            welcome(ui, ready, &picks, act);
                        } else if messages.is_empty() && turn.is_none() {
                            Stack::new().fill_width().pad(Pad::Page).gap(Gap::Tight).show(ui, |ui, _| {
                                Text::new("Bereit").role(TypeRole::Heading).show(ui);
                                muted(ui, "Schreib unten die erste Nachricht.");
                            });
                        }
                        let own = turn.as_ref().map(|r| r.answer);
                        let last = messages.last().map(|m| m.id);
                        for m in messages.iter() {
                            if Some(m.id) == own {
                                continue; // läuft gerade: unten live
                            }
                            let actions = match m.parent_id {
                                Some(_) if Some(m.id) == last && own.is_none() => Actions::CopyAndRegenerate,
                                _ => Actions::Copy,
                            };
                            stored_message(ui, m, actions, act);
                        }
                        if let Some(r) = turn {
                            let t = r.turn.get();
                            if !t.text.is_empty() {
                                message(ui, -1, Role::Assistant, &t.text, &t.reasoning, None, None, Actions::None, act);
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

    /// Ist die Antwort fertig, steht sie schon in der Datenbank: neu lesen.
    pub fn collect_finished_turn(&mut self) {
        let finished = self.turn.as_ref().is_some_and(|r| r.turn.lock().done);
        if finished {
            let r = self.turn.take().expect("geprüft");
            if let Some(e) = r.turn.lock().save_error.take() {
                self.notice = Some(format!("Antwort nicht vollständig gespeichert: {e}"));
            }
            self.reload_messages();
            self.reload_chats();
            // Das Modell ist jetzt geladen; die Liste soll es zeigen.
            self.core.refresh_models();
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
            let q = self.store.add_user_message(chat, self.input.trim())?;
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

    /// Verwirft die letzte Antwort (auch eine gescheiterte oder unterbrochene)
    /// und fragt mit demselben Verlauf noch einmal.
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
fn stored_message(ui: &mut Ui, m: &StoredMessage, actions: Actions, act: &Cell<Option<Act>>) {
    let reason = || m.error.clone().unwrap_or_default();
    let notice = match m.status {
        Status::Complete => None,
        Status::Streaming => Some((Tone::Info, "Antwort läuft noch (in einem anderen Fenster oder Prozess)".to_string())),
        Status::Interrupted => Some((Tone::Warn, format!("Unterbrochen: {}", reason()))),
        Status::Cancelled => Some((Tone::Warn, "abgebrochen".to_string())),
        Status::Error => Some((Tone::Bad, reason())),
    };
    message(ui, m.id, m.role, &m.content, &m.reasoning, m.metrics.as_ref(), notice, actions, act);
    for (i, c) in m.tool_calls.iter().enumerate() {
        Text::new(format!("ruft Tool {} auf: {}", c.name, c.arguments)).shade(Shade::Muted).role(TypeRole::Caption).id_salt(("tool", m.id, i)).show(ui);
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
                    .align(HAlign::Start)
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
    id: MessageId,
    role: Role,
    text: &str,
    reasoning: &str,
    metrics: Option<&Metrics>,
    notice: Option<(Tone, String)>,
    actions: Actions,
    act: &Cell<Option<Act>>,
) {
    if role == Role::User {
        // Die eigene Nachricht: als Blase. Eine kurze steht rechts, so breit wie
        // ihr Text; eine lange nimmt die Spalte und bricht in ihr um.
        let long = text.chars().count() > 40 || text.contains('\n');
        Row::new().fill_width().align(RowAlign::End).id_salt(("message", id)).show(ui, |ui, _| {
            let mut bubble = Stack::new().surface(SurfaceKind::Sunken).pad(Pad::Regular);
            bubble = if long { bubble.fill_width() } else { bubble.wrap_width(WrapWidth::Dialog) };
            bubble.show(ui, |ui, _| {
                SelectableText::new("Du", text).multiline().show(ui);
            });
        });
        return;
    }
    Stack::new().fill_width().gap(Gap::Stack).id_salt(("message", id)).show(ui, |ui, _| {
        if !reasoning.is_empty() {
            Section::new("Denkschritte").initially_open(false).show(ui, |ui, _| {
                Text::new(reasoning.to_string()).shade(Shade::Muted).show(ui);
            });
        }
        if !text.is_empty() {
            crate::markdown::show(ui, "antwort", text);
        }
        if let Some((tone, n)) = &notice {
            Notice::new(*tone, n.clone()).show(ui);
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
                act.set(Some(Act::Regenerate(id)));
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
