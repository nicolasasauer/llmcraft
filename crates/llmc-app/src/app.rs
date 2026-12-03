//! Das Fenster: Optionsleiste mit den Bereichen, der Körper des gewählten
//! Bereichs und die Statusleiste mit Grafikspeicher und Backends.

use crate::library::Library;
use crate::monitor::{MonitorView, Recorder};
use crate::state::{Loadable, Shared};
use crate::system::System;
use crate::workbench::Workbench;
use craft::ui::buttons::Button;
use craft::ui::choice::Segmented;
use craft::ui::contract::{Bind, Entry, Gap, Pad, Props as _, Scroll, Show as _, ShowContainer as _};
use craft::ui::display::{Badge, Divider, Progress, Text};
use craft::ui::layout_components::{Row, Stack};
use craft::ui::style::SurfaceKind;
use craft::ui::runtime::env::{RootEnv, WindowKey};
use craft::ui::runtime::frame::FrameInput;
use craft::ui::shell::app::ShellApp;
use craft::ui::shell::embed::CloseDecision;
use craft::ui::shell::AppShell;
use egui::{Context, Ui};
use llmc_core::human_bytes;
use llmc_engine::{BackendHealth, Engine, ListResult};
use llmc_hw::{GpuReport, Memory};
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum View {
    #[default]
    Library,
    Workbench,
    Monitor,
    System,
}

/// Hardware-Stand aus der jüngsten Messung des Monitors (jede Sekunde).
#[derive(Clone)]
pub struct Hardware {
    pub gpus: GpuReport,
    pub memory: Memory,
}

/// Was alle Bereiche teilen.
#[derive(Clone)]
pub struct Core {
    pub ctx: Context,
    pub rt: Arc<tokio::runtime::Runtime>,
    pub engine: Arc<Engine>,
    pub hub: llmc_hub::Hub,
    pub models: Shared<Loadable<ListResult>>,
    pub health: Shared<Loadable<Vec<BackendHealth>>>,
    pub hw: Shared<Option<Hardware>>,
    /// Misst CPU, GPU und Speicher jede Sekunde und hält 15 Minuten vor.
    pub monitor: Arc<llmc_hw::Monitor>,
    /// Laufende Aufzeichnung der Messungen, falls gestartet.
    pub recorder: Shared<Option<Recorder>>,
}

impl Core {
    /// Liest die Modelle aller Backends neu.
    pub fn refresh_models(&self) {
        let (engine, models, ctx) = (self.engine.clone(), self.models.clone(), self.ctx.clone());
        if self.models.lock().is_loading() {
            return;
        }
        models.set(Loadable::Loading);
        self.rt.spawn(async move {
            let list = engine.list().await;
            models.set(Loadable::Ready(list));
            ctx.request_repaint();
        });
    }

    pub fn refresh_health(&self) {
        let (engine, health, ctx) = (self.engine.clone(), self.health.clone(), self.ctx.clone());
        health.set(Loadable::Loading);
        self.rt.spawn(async move {
            let h = engine.health().await;
            health.set(Loadable::Ready(h));
            ctx.request_repaint();
        });
    }
}

pub struct App {
    core: Core,
    env: RootEnv,
    view: View,
    library: Library,
    workbench: Workbench,
    monitor: MonitorView,
    system: System,
}

impl App {
    pub fn new(ctx: Context) -> Self {
        let rt = Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(4)
                .enable_all()
                .thread_name("llmcraft-bg")
                .build()
                .expect("Tokio-Laufzeit"),
        );
        let hw: Shared<Option<Hardware>> = Shared::default();
        let recorder: Shared<Option<Recorder>> = Shared::default();
        let monitor = {
            let (hw, recorder, ctx) = (hw.clone(), recorder.clone(), ctx.clone());
            llmc_hw::Monitor::start_with(Duration::from_secs(1), crate::monitor::CAPACITY, move |s| {
                hw.set(Some(Hardware {
                    gpus: GpuReport { gpus: s.gpus.iter().map(|g| g.gpu.clone()).collect(), note: s.note.clone() },
                    memory: s.memory.clone(),
                }));
                if let Some(r) = recorder.lock().as_mut() {
                    r.write(s);
                }
                ctx.request_repaint();
            })
        };
        let core = Core {
            ctx: ctx.clone(),
            rt,
            engine: Arc::new(Engine::with_defaults()),
            hub: llmc_hub::Hub::new(),
            models: Shared::default(),
            health: Shared::default(),
            hw,
            monitor: Arc::new(monitor),
            recorder,
        };
        core.refresh_models();
        core.refresh_health();

        let mut env = RootEnv::default();
        env.mode = craft::theme::ModeChoice::System;
        App {
            library: Library::new(core.clone()),
            workbench: Workbench::new(core.clone()),
            monitor: MonitorView::new(core.clone()),
            system: System::new(core.clone()),
            core,
            env,
            view: View::default(),
        }
    }

    fn options_bar(&mut self, ui: &mut Ui) {
        let entries =
            [
                Entry::new(View::Library, "Bibliothek"),
                Entry::new(View::Workbench, "Chat"),
                Entry::new(View::Monitor, "Monitor"),
                Entry::new(View::System, "System"),
            ];
        ui.horizontal(|ui| {
            Segmented::new("Bereich", Bind::bound(&mut self.view), &entries).show(ui);
            ui.add_space(12.0);
            if self.view == View::Workbench {
                self.workbench.model_picker(ui);
            }
        });
        // Ein Modell aus der Bibliothek im Chat öffnen.
        if let Some(model) = self.library.take_open_in_chat() {
            self.workbench.select_model(model);
            self.view = View::Workbench;
        }
    }

    fn status_bar(&mut self, ui: &mut Ui) {
        ui.horizontal_centered(|ui| {
            let hw = self.core.hw.get();
            match hw.as_ref().and_then(|h| h.gpus.primary().cloned()) {
                Some(g) => {
                    let total = g.vram_total_bytes.get().copied();
                    let used = g.vram_used_bytes.get().copied();
                    Text::new(format!("{}:", g.name)).show(ui);
                    if let (Some(t), Some(u)) = (total, used) {
                        ui.allocate_ui(egui::vec2(120.0, 14.0), |ui| {
                            Progress::new((u as f32 / t.max(1) as f32).clamp(0.0, 1.0)).show(ui);
                        });
                        Text::new(format!("{} von {} VRAM", human_bytes(u), human_bytes(t))).show(ui);
                    } else {
                        Text::new(g.vram_used_bytes.explain(|b| human_bytes(*b))).show(ui);
                    }
                    // Stiller Überlauf in den System-RAM.
                    if let (Some(&shared), Some(t)) = (g.shared_used_bytes.get(), total) {
                        if shared >= 1 << 30 && t >= 2 << 30 {
                            Badge::new(format!("{} im System-RAM", human_bytes(shared)))
                                .variant(crate::app::soft(craft::theme::variant::Tone::Warn))
                                .tooltip("Reicht der Grafikspeicher nicht, legt der Treiber den Rest im Arbeitsspeicher ab. Ein Modell dort ist deutlich langsamer.")
                                .show(ui);
                        }
                    }
                }
                None => {
                    Text::new("GPU wird gelesen …").show(ui);
                }
            }
            if let Some(h) = hw.as_ref() {
                ui.add_space(12.0);
                Text::new(format!("RAM: {} frei", h.memory.available_bytes.show(|b| human_bytes(*b)))).show(ui);
            }
            ui.add_space(12.0);
            if let Some(list) = self.core.health.lock().ready() {
                // Nur was läuft; die fremden Backends sind optional.
                for b in list.iter().filter(|b| b.reachable) {
                    let tip = b.message.clone().unwrap_or_default();
                    Badge::new(b.backend).variant(crate::app::soft(craft::theme::variant::Tone::Good)).tooltip(tip).show(ui);
                }
            }
        });
    }

    fn body(&mut self, ui: &mut Ui) {
        match self.view {
            View::Library => self.library.ui(ui),
            View::Workbench => self.workbench.ui(ui),
            View::Monitor => self.monitor.ui(ui),
            View::System => self.system.ui(ui),
        }
    }
}

impl ShellApp for App {
    fn frame_input(&mut self) -> FrameInput {
        FrameInput::new(self.env.clone())
    }

    fn ui(&mut self, ui: &mut Ui) {
        AppShell::new(WindowKey::main())
            .options_bar(true, |_| None, |ui, _, app: &mut App| app.options_bar(ui))
            .status(true, |_| None, |ui, _, app: &mut App| app.status_bar(ui))
            .body(|ui, _, app: &mut App| app.body(ui))
            .show(ui, self);
    }

    fn close_requested(&mut self) -> CloseDecision {
        // Geladene Modelle freigeben, gestartete llama-server-Prozesse beenden.
        let engine = self.core.engine.clone();
        self.core.rt.block_on(async move { engine.shutdown().await });
        CloseDecision::Close
    }
}

/// Eine Listenzeile: links der Inhalt über die freie Breite, rechts die
/// Aktionen in ihrer eigenen Breite, darunter eine Trennlinie.
pub fn row(ui: &mut Ui, salt: impl egui::AsIdSalt, mut left: impl FnMut(&mut Ui), mut right: impl FnMut(&mut Ui)) {
    Row::new().fill_width().gap(Gap::Section).id_salt(salt).show(ui, |ui, _| {
        Stack::new().fill_width().gap(Gap::Tight).show(ui, |ui, _| left(ui));
        Row::new().gap(Gap::Item).show(ui, |ui, _| right(ui));
    });
    Divider::horizontal().show(ui);
}

/// Eine Karte: eigene Fläche mit Innenabstand und Überschrift, so breit wie
/// der Platz.
pub fn card(ui: &mut Ui, title: &str, add: impl FnMut(&mut Ui)) {
    card_with(ui, title, |_| {}, add);
}

/// Wie [`card`], mit Aktionen am Ende der Überschriftenzeile.
pub fn card_with(ui: &mut Ui, title: &str, mut actions: impl FnMut(&mut Ui), mut add: impl FnMut(&mut Ui)) {
    Stack::new().fill_width().surface(SurfaceKind::Panel).pad(Pad::Roomy).gap(Gap::Stack).id_salt(title).show(ui, |ui, _| {
        Row::new().fill_width().gap(Gap::Section).show(ui, |ui, _| {
            Stack::new().fill_width().show(ui, |ui, _| {
                Text::new(title.to_string()).role(craft::theme::TypeRole::Heading).show(ui);
            });
            Row::new().gap(Gap::Item).show(ui, |ui, _| actions(ui));
        });
        add(ui);
    });
}

/// Der Inhalt eines Bereichs: Rand zum Fenster, Abstand zwischen den Karten,
/// und er rollt, wenn er nicht passt.
pub fn page(ui: &mut Ui, mut add: impl FnMut(&mut Ui)) {
    Stack::new().fill().pad(Pad::Regular).gap(Gap::Section).scroll(Scroll::vertical()).show(ui, |ui, _| add(ui));
}

/// Ein Stapel mit dem üblichen Zeilenabstand, so breit wie der Platz.
pub fn rows(ui: &mut Ui, mut add: impl FnMut(&mut Ui)) {
    Stack::new().fill_width().gap(Gap::Stack).show(ui, |ui, _| add(ui));
}

/// Ein Hinweis in gedämpfter Schrift.
pub fn muted(ui: &mut Ui, text: impl Into<String>) {
    Text::new(text.into()).shade(craft::ui::display::Shade::Muted).show(ui);
}

/// Ein Badge-Ton: weiche Fläche in der Farbe des Tons.
pub fn soft(tone: craft::theme::variant::Tone) -> craft::theme::variant::Variant {
    craft::theme::variant::Variant::look(craft::theme::variant::Emphasis::Soft, tone)
}

/// Ein Knopf, der `true` liefert, wenn er geklickt wurde.
pub fn button(ui: &mut Ui, label: &str) -> bool {
    Button::new(label.to_string()).show(ui).clicks > 0
}

/// Wie [`button`], hervorgehoben.
pub fn primary(ui: &mut Ui, label: &str, enabled: bool) -> bool {
    Button::new(label.to_string()).variant(craft::theme::variant::Variant::PRIMARY).enabled(enabled).show(ui).clicks > 0
}
