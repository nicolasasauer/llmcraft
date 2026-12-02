//! Das Fenster: Optionsleiste mit den Bereichen, der Körper des gewählten
//! Bereichs und die Statusleiste mit Grafikspeicher und Backends.

use crate::library::Library;
use crate::state::{Loadable, Shared};
use crate::system::System;
use crate::workbench::Workbench;
use craft::theme::variant::{Emphasis, Tone, Variant};
use craft::ui::buttons::Button;
use craft::ui::choice::Segmented;
use craft::ui::contract::{Bind, Entry, Gap, LeastWidth, Props as _, Show as _};
use craft::ui::display::{Badge, Progress, Text};
use craft::ui::runtime::env::{Env, RootEnv, WindowKey};
use craft::ui::runtime::frame::FrameInput;
use craft::ui::shell::AppShell;
use craft::ui::shell::app::ShellApp;
use craft::ui::shell::embed::CloseDecision;
use egui::{Context, Ui};
use llmc_commands::{CmdError, Ctx, DoctorArgs, DoctorReport, ModelsArgs};
use llmc_core::human_bytes;
use llmc_engine::ListResult;
use llmc_hw::{GpuReport, Memory};
use llmc_l10n::{f, t};
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

/// Wie oft GPU und Arbeitsspeicher neu gelesen werden.
const HARDWARE_EVERY: Duration = Duration::from_secs(2);
/// Ab so viel geteiltem Speicher im System-RAM warnt die Statusleiste (1 GiB).
const SHARED_WARN_BYTES: u64 = 1 << 30;
/// Unter so viel eigenem Grafikspeicher ist geteilter Speicher der Normalfall (2 GiB).
const SHARED_WARN_MIN_VRAM: u64 = 2 << 30;

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum View {
    #[default]
    Library,
    Workbench,
    System,
}

/// Hardware-Stand, laufend neu gelesen.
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
    /// Zugang zu den Befehlen: Engine, Hub, Einstellungen, Chats.
    pub cmd: Ctx,
    pub models: Shared<Loadable<ListResult>>,
    pub report: Shared<Loadable<DoctorReport>>,
    pub hw: Shared<Option<Hardware>>,
}

impl Core {
    /// Führt einen Befehl im Hintergrund aus und legt sein Ergebnis in `slot`.
    pub fn load<T, Fut>(&self, slot: &Shared<Loadable<T>>, run: impl FnOnce(Ctx) -> Fut + Send + 'static)
    where
        T: Send + 'static,
        Fut: Future<Output = Result<T, CmdError>> + Send,
    {
        slot.set(Loadable::Loading);
        let (slot, ctx, cmd) = (slot.clone(), self.ctx.clone(), self.cmd.clone());
        self.rt.spawn(async move {
            slot.set(match run(cmd).await {
                Ok(v) => Loadable::Ready(v),
                Err(e) => Loadable::Failed(e.message),
            });
            ctx.request_repaint();
        });
    }

    /// Liest die Modelle aller Backends neu (`models.list`).
    pub fn refresh_models(&self) {
        if self.models.lock().is_loading() {
            return;
        }
        self.load(&self.models, |cmd| async move { llmc_commands::models(&cmd, ModelsArgs::default()).await });
    }

    /// Prüft Backends, Ordner und Hugging Face neu (`app.doctor`).
    pub fn refresh_report(&self) {
        if self.report.lock().is_loading() {
            return;
        }
        self.load(&self.report, |cmd| async move { llmc_commands::doctor(&cmd, DoctorArgs::default()).await });
    }
}

pub struct App {
    core: Core,
    env: RootEnv,
    view: View,
    library: Library,
    workbench: Workbench,
    system: System,
}

impl App {
    pub fn new(ctx: Context) -> Self {
        // Ohne Laufzeit läuft keine Hintergrundarbeit; die Einfaden-Laufzeit ist der Notbehelf,
        // wenn das System keine weiteren Threads hergibt.
        let rt = tokio::runtime::Builder::new_multi_thread().enable_all().thread_name("llmcraft-bg").build();
        let rt = match rt.or_else(|_| tokio::runtime::Builder::new_current_thread().enable_all().build()) {
            Ok(rt) => Arc::new(rt),
            Err(e) => {
                eprintln!("LLM Craft could not start its background runtime: {e}");
                std::process::exit(1);
            }
        };
        let cmd = {
            let _inside = rt.enter();
            Ctx::with_defaults()
        };
        llmc_l10n::set_language(&cmd.settings.get().general.language);
        let core = Core { ctx: ctx.clone(), rt, cmd, models: Shared::default(), report: Shared::default(), hw: Shared::default() };
        core.refresh_models();
        core.refresh_report();
        spawn_hardware_watch(core.hw.clone(), ctx);

        let mut env = RootEnv::default();
        env.mode = craft::theme::ModeChoice::System;
        App {
            library: Library::new(core.clone()),
            workbench: Workbench::new(core.clone()),
            system: System::new(core.clone()),
            core,
            env,
            view: View::default(),
        }
    }

    fn options_bar(&mut self, ui: &mut Ui) {
        let entries = [Entry::new(View::Library, t("Library")), Entry::new(View::Workbench, t("Chat")), Entry::new(View::System, t("System"))];
        ui.horizontal(|ui| {
            Segmented::new(t("Area"), Bind::bound(&mut self.view), &entries).show(ui);
            gap(ui, Gap::Section);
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
                    if let (Some(total), Some(used)) = (total, used) {
                        let size = egui::vec2(width(ui, LeastWidth::DialogButton), ui.spacing().interact_size.y);
                        ui.allocate_ui(size, |ui| {
                            Progress::new((used as f32 / total.max(1) as f32).clamp(0.0, 1.0)).show(ui);
                        });
                        Text::new(f("{used} of {total} VRAM", &[("used", &human_bytes(used)), ("total", &human_bytes(total))])).show(ui);
                    } else {
                        Text::new(g.vram_used_bytes.explain(|b| human_bytes(*b))).show(ui);
                    }
                    // Stiller Überlauf in den System-RAM.
                    if let (Some(&shared), Some(total)) = (g.shared_used_bytes.get(), total)
                        && shared >= SHARED_WARN_BYTES
                        && total >= SHARED_WARN_MIN_VRAM
                    {
                        Badge::new(f("{size} in system RAM", &[("size", &human_bytes(shared))]))
                            .variant(soft(Tone::Warn))
                            .tooltip(t("When graphics memory runs out, the driver puts the rest into main memory. A model there is much slower."))
                            .show(ui);
                    }
                }
                None if hw.is_some() => {
                    Text::new(t("no GPU found")).show(ui);
                }
                None => {
                    Text::new(t("Reading the GPU…")).show(ui);
                }
            }
            if let Some(h) = hw.as_ref() {
                gap(ui, Gap::Section);
                Text::new(f("RAM: {free} free", &[("free", &h.memory.available_bytes.show(|b| human_bytes(*b)))])).show(ui);
            }
            gap(ui, Gap::Section);
            if let Some(report) = self.core.report.lock().ready() {
                // Nur was läuft; die fremden Backends sind optional.
                for b in report.backends.iter().filter(|b| b.reachable) {
                    let tip = b.message.clone().unwrap_or_default();
                    Badge::new(b.backend).variant(soft(Tone::Good)).tooltip(tip).show(ui);
                }
            }
        });
    }

    fn body(&mut self, ui: &mut Ui) {
        // Der Inhalt hält den Abstand zum Fensterrand, den das Theme für Flächen vorgibt.
        let pad = Env::of(ui).tokens.tokens().space.pad.regular;
        egui::Frame::new().inner_margin(pad).show(ui, |ui| match self.view {
            View::Library => self.library.ui(ui),
            View::Workbench => self.workbench.ui(ui),
            View::System => self.system.ui(ui),
        });
    }
}

/// Liest GPU und RAM laufend in einem eigenen Thread. Gelingt der Thread nicht,
/// bleibt die Anzeige bei „wird gelesen“; der Rest der App läuft weiter.
fn spawn_hardware_watch(hw: Shared<Option<Hardware>>, ctx: Context) {
    let spawned = std::thread::Builder::new().name("llmcraft-hw".into()).spawn(move || {
        loop {
            hw.set(Some(Hardware { gpus: llmc_hw::gpus(), memory: llmc_hw::memory() }));
            ctx.request_repaint();
            std::thread::sleep(HARDWARE_EVERY);
        }
    });
    if let Err(e) = spawned {
        eprintln!("LLM Craft cannot watch the hardware: {e}");
    }
}

impl ShellApp for App {
    fn frame_input(&mut self) -> FrameInput {
        FrameInput::new(self.env.clone())
    }

    fn ui(&mut self, ui: &mut Ui) {
        // Geänderte Einstellungen speichern, sobald sie zur Ruhe gekommen sind.
        if let Some(deadline) = self.core.cmd.settings.tick() {
            ui.ctx().request_repaint_after(deadline.saturating_duration_since(web_time::Instant::now()));
        }
        AppShell::new(WindowKey::main())
            .options_bar(true, |_| None, |ui, _, app: &mut App| app.options_bar(ui))
            .status(true, |_| None, |ui, _, app: &mut App| app.status_bar(ui))
            .body(|ui, _, app: &mut App| app.body(ui))
            .show(ui, self);
    }

    fn close_requested(&mut self) -> CloseDecision {
        self.workbench.stop();
        if let Err(e) = self.core.cmd.settings.flush() {
            eprintln!("LLM Craft could not save its settings: {e}");
        }
        // Geladene Modelle freigeben, gestartete llama-server-Prozesse beenden.
        let engine = self.core.cmd.engine.clone();
        self.core.rt.block_on(async move { engine.shutdown().await });
        CloseDecision::Close
    }
}

/// Ein Abstand aus dem Theme.
pub fn gap(ui: &mut Ui, gap: Gap) {
    ui.add_space(gap.points(ui));
}

/// Eine Breite aus dem Theme.
pub fn width(ui: &Ui, role: LeastWidth) -> f32 {
    role.points(Env::of(ui).tokens.tokens())
}

/// Eine Listenzeile: links der Inhalt, rechts so viele Knöpfe und Marken, wie
/// `actions` nennt. Ohne Rechts-nach-links-Layout, das die Craft-Knöpfe nicht
/// treffen lässt.
pub fn row<L, R>(ui: &mut Ui, actions: f32, left: impl FnOnce(&mut Ui) -> L, right: impl FnOnce(&mut Ui) -> R) -> (L, R) {
    let actions_w = width(ui, LeastWidth::DialogButton) * actions;
    let least = width(ui, LeastWidth::DialogButton);
    ui.horizontal(|ui| {
        let w = (ui.available_width() - actions_w).max(least);
        let l = ui
            .allocate_ui_with_layout(egui::vec2(w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                ui.set_min_width(w);
                left(ui)
            })
            .inner;
        (l, right(ui))
    })
    .inner
}

/// Ein Badge-Ton: weiche Fläche in der Farbe des Tons.
pub fn soft(tone: Tone) -> Variant {
    Variant::look(Emphasis::Soft, tone)
}

/// Ein Knopf, der `true` liefert, wenn er geklickt wurde.
pub fn button(ui: &mut Ui, label: &str) -> bool {
    Button::new(label.to_string()).show(ui).clicks > 0
}

/// Wie [`button`], hervorgehoben.
pub fn primary(ui: &mut Ui, label: &str, enabled: bool) -> bool {
    Button::new(label.to_string()).variant(Variant::PRIMARY).enabled(enabled).show(ui).clicks > 0
}
