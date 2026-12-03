//! Start: der Stand auf einen Blick. Oben vier Kennzahlen, darunter je Modell
//! eine Kachel, die den Chat damit öffnet, die letzten Chats und laufende
//! Downloads.

use crate::app::{card_with, muted, Core};
use crate::state::Loadable;
use craft::behavior::{ColumnWidth, IconId};
use craft::theme::variant::Variant;
use craft::theme::{Rgba, TypeRole};
use craft::ui::buttons::Button;
use craft::ui::contract::{Gap, Pad, Props as _, RowAlign, Scroll, Show as _, ShowContainer as _, Sizing};
use craft::ui::display::{Elide, Icon, Progress, Shade, Spinner, Text};
use craft::ui::layout::empty_cell;
use craft::ui::layout_components::{Grid, Row, Stack};
use craft::ui::notices::Notice;
use craft::ui::primitives::{HAlign, IconSpec};
use craft::ui::style::{StyleCx, SurfaceKind};
use egui::Ui;
use llmc_core::human_bytes;
use llmc_engine::{ModelEntry, ModelState};
use llmc_store::{ChatId, ChatSummary};
use std::cell::Cell;

/// Wohin die Startseite führt.
pub enum Go {
    /// Neuer Chat mit diesem Modell (`backend/id`).
    Model(String),
    Chat(ChatId),
    NewChat,
    Library,
}

/// Ein laufender Download, wie die Startseite ihn zeigt.
pub struct Loading {
    pub label: String,
    pub fraction: f32,
    pub line: String,
}

/// So viele Modelle stehen im Schnellstart; der Rest liegt unter „Modelle“.
const QUICK: usize = 9;
/// So viele Chats zeigt die Startseite.
const RECENT: usize = 5;
const QUICK_COLUMNS: [ColumnWidth; 3] = [ColumnWidth::fill(1.0), ColumnWidth::fill(1.0), ColumnWidth::fill(1.0)];

pub struct Home {
    core: Core,
}

impl Home {
    pub fn new(core: Core) -> Self {
        Home { core }
    }

    pub fn ui(&mut self, ui: &mut Ui, chats: &[ChatSummary], downloads: &[Loading]) -> Option<Go> {
        let go: Cell<Option<Go>> = Cell::new(None);
        let tints = Tints::of(ui);
        Stack::new().fill().pad(Pad::Page).gap(Gap::Section).scroll(Scroll::vertical()).show(ui, |ui, _| {
            Stack::new().fill_width().gap(Gap::Tight).id_salt("head").show(ui, |ui, _| {
                Text::new("Guten Tag!").role(TypeRole::Display).show(ui);
                muted(ui, "Deine Modelle laufen auf diesem Rechner; nichts verlässt ihn.");
            });
            self.stats(ui, chats);
            self.quick_start(ui, &tints, &go);
            downloads_card(ui, downloads);
            recent_chats(ui, chats, &go);
        });
        go.take()
    }

    fn stats(&self, ui: &mut Ui, chats: &[ChatSummary]) {
        let hw = self.core.hw.get();
        let gpu = hw.as_ref().and_then(|h| h.gpus.primary().cloned());
        let models = self.core.models.get();
        let list = models.ready().map(|l| l.models.as_slice());
        Row::new().fill_width().gap(Gap::Section).id_salt("stats").show(ui, |ui, _| {
            match &gpu {
                Some(g) => {
                    let free = g.vram_total_bytes.get().zip(g.vram_used_bytes.get()).map(|(t, u)| t.saturating_sub(*u));
                    let value = free.map(human_bytes).unwrap_or_else(|| "—".into());
                    stat(ui, "gauge", "Grafikspeicher frei", &value, &format!("von {} · {}", g.vram_total_bytes.show(|b| human_bytes(*b)), g.name));
                }
                None => stat(ui, "gauge", "Grafikspeicher frei", "—", if hw.is_some() { "keine GPU erkannt" } else { "wird gemessen …" }),
            }
            match list {
                Some(list) => {
                    let loaded: Vec<&ModelEntry> = list.iter().filter(|m| m.state == ModelState::Loaded).collect();
                    match loaded.as_slice() {
                        [] => stat(ui, "sparkles", "Geladen", "kein Modell", "das erste Senden lädt eins"),
                        [m] => stat(ui, "sparkles", "Geladen", &m.id, &m.vram_bytes.get().map(|b| format!("{} Grafikspeicher", human_bytes(*b))).unwrap_or_else(|| "antwortet sofort".into())),
                        many => stat(ui, "sparkles", "Geladen", &format!("{} Modelle", many.len()), "antworten sofort"),
                    }
                    let disk: u64 = list.iter().filter_map(|m| m.disk_bytes.get()).sum();
                    stat(ui, "layers", "Modelle", &list.len().to_string(), &format!("{} auf der Platte", human_bytes(disk)));
                }
                None => {
                    stat(ui, "sparkles", "Geladen", "—", "Modelle werden gelesen …");
                    stat(ui, "layers", "Modelle", "—", "Modelle werden gelesen …");
                }
            }
            let detail = match chats.first() {
                Some(c) => format!("zuletzt {}", ago(llmc_store::now_ms(), c.updated_at)),
                None => "noch keiner".to_string(),
            };
            stat(ui, "note", "Chats", &chats.len().to_string(), &detail);
        });
    }

    fn quick_start(&self, ui: &mut Ui, tints: &Tints, go: &Cell<Option<Go>>) {
        Stack::new().fill_width().gap(Gap::Stack).id_salt("quick").show(ui, |ui, _| {
            Text::new("Schnellstart").role(TypeRole::Heading).show(ui);
            let models = self.core.models.get();
            let list = match &models {
                Loadable::Idle | Loadable::Loading => {
                    Row::new().gap(Gap::Item).show(ui, |ui, _| {
                        Spinner::new().show(ui);
                        muted(ui, "Modelle werden gelesen …");
                    });
                    return;
                }
                Loadable::Failed(e) => {
                    Notice::new(craft::theme::variant::Tone::Bad, e.clone()).show(ui);
                    return;
                }
                Loadable::Ready(list) => list,
            };
            // Geladene zuerst: sie antworten sofort.
            let mut picks: Vec<&ModelEntry> = list.models.iter().filter(|m| m.embedding.get() != Some(&true)).collect();
            picks.sort_by_key(|m| m.state != ModelState::Loaded);
            if picks.is_empty() {
                empty(ui, "layers", "Noch kein Modell", "Bei Hugging Face findest du welche, die auf diesen Rechner passen.", "Modelle suchen", "search", || {
                    go.set(Some(Go::Library))
                });
                return;
            }
            let shown = picks.len().min(QUICK);
            Grid::new(&QUICK_COLUMNS).fill_width().gap(Gap::Stack).id_salt("tiles").show(ui, |ui, _| {
                for m in &picks[..shown] {
                    let detail = if m.state == ModelState::Loaded {
                        "geladen".to_string()
                    } else {
                        format!("{} · {}", m.quantization.show(|s| s.clone()), m.disk_bytes.show(|b| human_bytes(*b)))
                    };
                    let clicked = Button::new(m.id.clone())
                        .icon(IconId::new("sparkles"))
                        .trailing_icon(IconSpec::svg(IconId::new("play")))
                        .detail(detail)
                        .tint(tints.of_model(&m.id))
                        .align(HAlign::Start)
                        .sizing(Sizing::FillWidth)
                        .tooltip(format!("Chat mit {} beginnen", m.id))
                        .id_salt(m.full_name())
                        .show(ui)
                        .clicks
                        > 0;
                    if clicked {
                        go.set(Some(Go::Model(m.full_name())));
                    }
                }
                // Die letzte Zeile auffüllen, damit die Kacheln ihre Breite behalten.
                for _ in 0..(QUICK_COLUMNS.len() - shown % QUICK_COLUMNS.len()) % QUICK_COLUMNS.len() {
                    empty_cell(ui);
                }
            });
            if picks.len() > shown {
                Row::new().show(ui, |ui, _| {
                    let label = format!("Alle {} Modelle ansehen", picks.len());
                    if Button::new(label).icon(IconId::new("layers")).variant(Variant::GHOST).show(ui).clicks > 0 {
                        go.set(Some(Go::Library));
                    }
                });
            }
        });
    }
}

/// Eine Kennzahl: Symbol und Name, groß der Wert, darunter eine Zeile dazu.
/// Die Kacheln einer Reihe teilen sich die Breite.
fn stat(ui: &mut Ui, icon: &'static str, title: &str, value: &str, detail: &str) {
    Stack::new().fill_width().surface(SurfaceKind::Panel).pad(Pad::Roomy).gap(Gap::Tight).id_salt(title).show(ui, |ui, _| {
        Row::new().gap(Gap::Item).show(ui, |ui, _| {
            Icon::new(IconSpec::svg(IconId::new(icon))).show(ui);
            Text::new(title.to_string()).role(TypeRole::Label).shade(Shade::Muted).show(ui);
        });
        Text::new(value.to_string()).role(TypeRole::Title).elide(Elide::End).show(ui);
        Text::new(detail.to_string()).role(TypeRole::Caption).shade(Shade::Muted).elide(Elide::End).show(ui);
    });
}

fn downloads_card(ui: &mut Ui, downloads: &[Loading]) {
    if downloads.is_empty() {
        return;
    }
    card_with(ui, "Downloads", |_| {}, |ui| {
        for (i, d) in downloads.iter().enumerate() {
            Stack::new().fill_width().gap(Gap::Tight).id_salt(("dl", i)).show(ui, |ui, _| {
                Text::new(format!("{} – {}", d.label, d.line)).elide(Elide::Middle).show(ui);
                Progress::new(d.fraction).show(ui);
            });
        }
    });
}

fn recent_chats(ui: &mut Ui, chats: &[ChatSummary], go: &Cell<Option<Go>>) {
    Stack::new().fill_width().gap(Gap::Stack).id_salt("recent").show(ui, |ui, _| {
        Text::new("Letzte Chats").role(TypeRole::Heading).show(ui);
        if chats.is_empty() {
            empty(ui, "note", "Noch kein Chat", "Wähle oben ein Modell und stell deine erste Frage.", "Chat beginnen", "plus", || go.set(Some(Go::NewChat)));
            return;
        }
        let now = llmc_store::now_ms();
        Stack::new().fill_width().surface(SurfaceKind::Panel).pad(Pad::Regular).gap(Gap::Tight).id_salt("list").show(ui, |ui, _| {
            for c in chats.iter().take(RECENT) {
                Row::new().fill_width().gap(Gap::Section).id_salt(("chat", c.id)).show(ui, |ui, _| {
                    let title = if c.title.is_empty() { "(leer)".to_string() } else { c.title.clone() };
                    let open = Button::new(title)
                        .icon(IconId::new("note"))
                        .detail(c.model.clone())
                        .variant(Variant::GHOST)
                        .align(HAlign::Start)
                        .sizing(Sizing::FillWidth)
                        .show(ui)
                        .clicks
                        > 0;
                    if open {
                        go.set(Some(Go::Chat(c.id)));
                    }
                    muted(ui, ago(now, c.updated_at));
                });
            }
        });
    });
}

/// Ein leerer Bereich: Symbol, was fehlt, ein Satz dazu und der Knopf, der es
/// behebt, in der Mitte.
fn empty(ui: &mut Ui, icon: &'static str, title: &str, text: &str, action: &str, action_icon: &'static str, mut act: impl FnMut()) {
    Stack::new().fill_width().surface(SurfaceKind::Panel).pad(Pad::Page).gap(Gap::Stack).id_salt(("empty", title)).show(ui, |ui, _| {
        let centred = |ui: &mut Ui, salt: &'static str, add: &mut dyn FnMut(&mut Ui)| {
            Row::new().fill_width().align(RowAlign::Center).id_salt(salt).show(ui, |ui, _| add(ui));
        };
        centred(ui, "icon", &mut |ui| {
            Icon::new(IconSpec::svg(IconId::new(icon))).show(ui);
        });
        centred(ui, "title", &mut |ui| {
            Text::new(title.to_string()).role(TypeRole::BodyStrong).show(ui);
        });
        centred(ui, "text", &mut |ui| muted(ui, text));
        centred(ui, "action", &mut |ui| {
            if Button::new(action.to_string()).icon(IconId::new(action_icon)).variant(Variant::PRIMARY).show(ui).clicks > 0 {
                act();
            }
        });
    });
}

/// Die Farben der Schnellstart-Kacheln: je Modellfamilie eine Datenfarbe des
/// Themes, zur Fläche hin aufgehellt, damit die Schrift darauf lesbar bleibt.
struct Tints([Rgba; 8]);

impl Tints {
    fn of(ui: &Ui) -> Self {
        StyleCx::with_root(ui.ctx(), |cx| {
            let c = &cx.tokens.tokens().color;
            Tints(c.data.series.map(|s| mix(c.surface.background, s, 0.18)))
        })
    }

    fn of_model(&self, id: &str) -> Rgba {
        // FNV-1a über den Familiennamen: dieselbe Familie, dieselbe Farbe, bei jedem Start.
        let hash = family(id).bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
        self.0[(hash % self.0.len() as u64) as usize]
    }
}

/// Die Modellfamilie aus der ID: „bartowski/Qwen2.5-Coder-7B“ → „qwen“.
fn family(id: &str) -> String {
    let name = id.rsplit('/').next().unwrap_or(id);
    let family: String = name.chars().take_while(|c| c.is_alphabetic()).flat_map(char::to_lowercase).collect();
    if family.is_empty() { name.to_lowercase() } else { family }
}

/// `t` des Wegs von `a` nach `b`, je Kanal.
fn mix(a: Rgba, b: Rgba, t: f32) -> Rgba {
    let ch = |i: usize| (f32::from(a.0[i]) + (f32::from(b.0[i]) - f32::from(a.0[i])) * t).round() as u8;
    Rgba([ch(0), ch(1), ch(2), 255])
}

/// Wie lange ein Zeitpunkt her ist, in Worten.
fn ago(now_ms: i64, then_ms: i64) -> String {
    let minutes = (now_ms - then_ms).max(0) / 60_000;
    match minutes {
        0 => "gerade eben".to_string(),
        1..=59 => format!("vor {minutes} Min."),
        60..=1439 => format!("vor {} Std.", minutes / 60),
        1440..=2879 => "gestern".to_string(),
        _ => format!("vor {} Tagen", minutes / 1440),
    }
}

#[cfg(test)]
mod tests {
    use super::{ago, family};

    #[test]
    fn family_from_id() {
        assert_eq!(family("bartowski/Qwen2.5-Coder-7B-GGUF"), "qwen");
        assert_eq!(family("gemma-3-4b-it"), "gemma");
        assert_eq!(family("llama3.2:3b"), "llama");
        assert_eq!(family("4b-model"), "4b-model");
    }

    #[test]
    fn ago_in_words() {
        let min = 60_000;
        assert_eq!(ago(10 * min, 10 * min), "gerade eben");
        assert_eq!(ago(10 * min, 5 * min), "vor 5 Min.");
        assert_eq!(ago(200 * min, 0), "vor 3 Std.");
        assert_eq!(ago(1500 * min, 0), "gestern");
        assert_eq!(ago(3 * 1440 * min, 0), "vor 3 Tagen");
        // Eine Uhr, die zurückgestellt wurde.
        assert_eq!(ago(0, 5 * min), "gerade eben");
    }
}
