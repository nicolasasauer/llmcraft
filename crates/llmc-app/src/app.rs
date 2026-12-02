//! Das Fenster: links die Seitenleiste mit Marke, Bereichen und
//! Hardware-Anzeige, rechts der gewählte Bereich, unten die Statusleiste.

use crate::connect::Connect;
use crate::discover::Discover;
use crate::kit::{self, Pal};
use crate::library::Library;
use crate::state::{Loadable, Shared};
use crate::system::System;
use crate::workbench::Workbench;
use craft::theme::variant::Tone;
use craft::ui::buttons::Button;
use craft::ui::contract::{Props as _, Show as _};
use craft::ui::display::{Badge, Text};
use craft::ui::primitives::paint_icon;
use craft::ui::runtime::env::{Env, RootEnv, WindowKey};
use craft::ui::runtime::frame::FrameInput;
use craft::ui::shell::AppShell;
use craft::ui::shell::app::ShellApp;
use craft::ui::shell::embed::CloseDecision;
use craft::ui::style::StyleColor;
use egui::{Context, CornerRadius, Rect, Sense, Ui, Vec2};
use llmc_commands::{CmdError, Ctx, DoctorArgs, DoctorReport, ModelsArgs};
use llmc_core::human_bytes;
use llmc_engine::{BackendHealth, ListResult};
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

/// Die Farbe von LLM Craft: das Feld hinter dem Papagei.
pub const BRAND: [u8; 4] = [0x2c, 0x7a, 0x87, 0xff];

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum View {
    #[default]
    Chat,
    Library,
    Discover,
    Connect,
    System,
}

impl View {
    const ALL: [View; 5] = [View::Chat, View::Library, View::Discover, View::Connect, View::System];

    fn label(self) -> &'static str {
        match self {
            View::Chat => t("Chat"),
            View::Library => t("Library"),
            View::Discover => t("Discover"),
            View::Connect => t("Connect"),
            View::System => t("System"),
        }
    }

    fn icon(self) -> &'static str {
        match self {
            View::Chat => "note",
            View::Library => "layers",
            View::Discover => "globe",
            View::Connect => "link",
            View::System => "gauge",
        }
    }
}

/// Hardware-Stand, alle zwei Sekunden neu gelesen.
#[derive(Clone)]
pub struct Hardware {
    pub gpus: GpuReport,
    pub memory: Memory,
}

/// Was ein Bereich vom Fenster verlangt.
#[derive(Clone, Debug, Default)]
pub enum Request {
    #[default]
    None,
    /// Zu einem Bereich wechseln.
    Go(View),
    /// Ein Modell im Chat öffnen.
    Chat(String),
}

/// Was alle Bereiche teilen.
#[derive(Clone)]
pub struct Core {
    pub ctx: Context,
    pub rt: Arc<tokio::runtime::Runtime>,
    /// Zugang zu den Befehlen: Engine, Hub, Einstellungen, Chats.
    pub cmd: Ctx,
    pub models: Shared<Loadable<ListResult>>,
    pub health: Shared<Loadable<Vec<BackendHealth>>>,
    /// Der ganze Bericht von `app.doctor`: Ordner, Hugging Face, Token.
    pub report: Shared<Loadable<DoctorReport>>,
    pub hw: Shared<Option<Hardware>>,
    pub request: Shared<Request>,
    /// Beispieldaten statt echter Backends (`LLMCRAFT_DEMO=1`), für Screenshots.
    pub demo: bool,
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
        if self.demo || self.models.lock().is_loading() {
            return;
        }
        self.load(&self.models, |cmd| async move { llmc_commands::models(&cmd, ModelsArgs::default()).await });
    }

    /// Prüft Backends, Ordner und Hugging Face neu (`app.doctor`).
    pub fn refresh_health(&self) {
        if self.demo || self.report.lock().is_loading() {
            return;
        }
        self.health.set(Loadable::Loading);
        let health = self.health.clone();
        self.load(&self.report, move |cmd| async move {
            let report = llmc_commands::doctor(&cmd, DoctorArgs::default()).await;
            health.set(match &report {
                Ok(r) => Loadable::Ready(r.backends.clone()),
                Err(e) => Loadable::Failed(e.message.clone()),
            });
            report
        });
    }

    /// Bittet das Fenster um einen Wechsel.
    pub fn ask(&self, r: Request) {
        self.request.set(r);
    }
}

pub struct App {
    core: Core,
    env: RootEnv,
    view: View,
    library: Library,
    discover: Discover,
    connect: Connect,
    workbench: Workbench,
    system: System,
    logo: Option<egui::TextureHandle>,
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
        let demo = std::env::var("LLMCRAFT_DEMO").is_ok_and(|v| v == "1");
        let cmd = {
            let _inside = rt.enter();
            if demo { crate::demo::ctx() } else { Ctx::with_defaults() }
        };
        llmc_l10n::set_language(&cmd.settings.get().general.language);
        let core = Core {
            ctx: ctx.clone(),
            rt,
            cmd,
            models: Shared::default(),
            health: Shared::default(),
            report: Shared::default(),
            hw: Shared::default(),
            request: Shared::default(),
            demo,
        };
        if demo {
            crate::demo::fill(&core);
        } else {
            core.refresh_models();
            core.refresh_health();
            spawn_hardware_watch(core.hw.clone(), ctx.clone());
        }
        set_window_icon(&ctx);

        // Petrol, die Farbe des Icons, als Akzent (wie VectorCraft sein Korallrot).
        let mut env = RootEnv::default().accent(Some(craft::theme::Rgba(BRAND)));
        env.mode = craft::theme::ModeChoice::System;
        if demo && std::env::var("LLMCRAFT_DEMO_MODE").is_ok_and(|m| m == "dark") {
            env.mode = craft::theme::ModeChoice::Dark;
        }
        let mut app = App {
            library: Library::new(core.clone()),
            discover: Discover::new(core.clone()),
            connect: Connect::new(core.clone()),
            workbench: Workbench::new(core.clone()),
            system: System::new(core.clone()),
            core,
            env,
            view: View::default(),
            logo: None,
        };
        if demo {
            crate::demo::scene(&mut app.view, &mut app.workbench, &mut app.discover);
        }
        app
    }

    fn sidebar(&mut self, ui: &mut Ui) {
        let pal = Pal::of(ui);
        let logo = self.logo.get_or_insert_with(|| load_logo(ui.ctx())).clone();

        // Marke
        ui.add_space(18.0);
        ui.horizontal(|ui| {
            ui.add_space(14.0);
            ui.add(egui::Image::new((logo.id(), Vec2::splat(38.0))).corner_radius(CornerRadius::same(9)));
            ui.add_space(4.0);
            ui.vertical(|ui| {
                ui.add_space(1.0);
                Text::new("LLM Craft").role(craft::theme::TypeRole::Title).show(ui);
                Text::new(t("Local language models")).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
            });
        });
        ui.add_space(22.0);

        // Bereiche
        let counts = self.counts();
        for v in View::ALL {
            let badge = match v {
                View::Library => counts.0.filter(|&n| n > 0).map(|n| n.to_string()),
                View::Discover => (counts.1 > 0).then(|| counts.1.to_string()),
                _ => None,
            };
            if nav_item(ui, &pal, v.icon(), v.label(), badge.as_deref(), self.view == v) {
                self.view = v;
            }
        }

        // Hardware unten in der Leiste
        let hw_h = 156.0;
        let room = ui.available_height() - hw_h;
        if room > 0.0 {
            ui.add_space(room);
        }
        ui.horizontal(|ui| {
            ui.add_space(12.0);
            ui.vertical(|ui| {
                ui.set_width(ui.available_width() - 12.0);
                self.hardware_card(ui);
            });
        });
    }

    /// Anzahl der Modelle und laufenden Downloads, für die Zähler der Leiste.
    fn counts(&self) -> (Option<usize>, usize) {
        let models = self.core.models.lock().ready().map(|l| l.models.len());
        (models, self.discover.running_downloads())
    }

    fn hardware_card(&mut self, ui: &mut Ui) {
        let hw = self.core.hw.get();
        kit::well(ui, |ui| match hw.as_ref() {
            Some(h) => {
                match h.gpus.primary() {
                    Some(g) => {
                        let total = g.vram_total_bytes.get().copied();
                        let used = g.vram_used_bytes.get().copied();
                        let (value, frac) = match (used, total) {
                            (Some(u), Some(total)) => (format!("{} / {}", human_bytes(u), human_bytes(total)), Some(u as f32 / total.max(1) as f32)),
                            _ => (g.vram_used_bytes.show(|b| human_bytes(*b)), None),
                        };
                        kit::meter(ui, t("Graphics memory"), &value, frac);
                        Text::new(kit::ellipsize_middle(&g.name, 30))
                            .role(craft::theme::TypeRole::Caption)
                            .shade(craft::ui::display::Shade::Faint)
                            .show(ui);
                    }
                    None => {
                        kit::meter(ui, t("Graphics memory"), t("no GPU"), None);
                    }
                }
                ui.add_space(8.0);
                let total = h.memory.total_bytes.get().copied();
                let avail = h.memory.available_bytes.get().copied();
                let (value, frac) = match (avail, total) {
                    (Some(a), Some(total)) => (f("{size} free", &[("size", &human_bytes(a))]), Some(1.0 - a as f32 / total.max(1) as f32)),
                    _ => (h.memory.available_bytes.show(|b| human_bytes(*b)), None),
                };
                kit::meter(ui, t("Main memory"), &value, frac);
            }
            None => {
                Text::new(t("Reading the hardware…")).shade(craft::ui::display::Shade::Muted).show(ui);
            }
        });
    }

    fn status_bar(&mut self, ui: &mut Ui) {
        ui.horizontal_centered(|ui| {
            ui.add_space(6.0);
            // Backends als Punkte mit Namen
            match self.core.health.lock().ready() {
                Some(list) => {
                    let pal = Pal::of(ui);
                    for b in list {
                        let color = if b.reachable { pal.good } else { pal.faint };
                        let tip = match (&b.version, &b.message) {
                            (Some(v), _) if b.reachable => f("{backend} {version} ready", &[("backend", backend_name(b.backend)), ("version", v)]),
                            (_, Some(m)) => format!("{}: {m}", backend_name(b.backend)),
                            _ => backend_name(b.backend).to_string(),
                        };
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            kit::dot(ui, color);
                            Text::new(backend_name(b.backend)).role(craft::theme::TypeRole::Caption).show(ui);
                        })
                        .response
                        .on_hover_text(tip);
                        ui.add_space(8.0);
                    }
                }
                None => {
                    Text::new(t("Checking the backends…")).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
                }
            }

            // Rechts: laufender Download, Warnung bei ausgelagertem VRAM
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_space(6.0);
                if let Some((label, frac)) = self.discover.active_download() {
                    ui.allocate_ui(egui::vec2(120.0, 14.0), |ui| {
                        craft::ui::display::Progress::new(frac).show(ui);
                    });
                    Text::new(format!("{} · {:.0} %", kit::ellipsize_middle(&label, 36), frac * 100.0))
                        .role(craft::theme::TypeRole::Caption)
                        .show(ui);
                    ui.add_space(12.0);
                }
                let hw = self.core.hw.get();
                if let Some(g) = hw.as_ref().and_then(|h| h.gpus.primary().cloned())
                    && let (Some(&shared), Some(&total)) = (g.shared_used_bytes.get(), g.vram_total_bytes.get())
                    && shared >= SHARED_WARN_BYTES
                    && total >= SHARED_WARN_MIN_VRAM
                {
                    Badge::new(f("{size} of VRAM in system RAM", &[("size", &human_bytes(shared))]))
                        .variant(soft(Tone::Warn))
                        .tooltip(t("When graphics memory runs out, the driver puts the rest into main memory. A model there is much slower."))
                        .show(ui);
                }
            });
        });
    }

    fn body(&mut self, ui: &mut Ui) {
        // Wünsche der Bereiche erfüllen
        match std::mem::take(&mut *self.core.request.lock()) {
            Request::None => {}
            Request::Go(v) => self.view = v,
            Request::Chat(model) => {
                self.workbench.select_model(model);
                self.view = View::Chat;
            }
        }

        let pal = Pal::of(ui);
        let full = ui.available_rect_before_wrap();
        let side_w = 232.0;
        let side = Rect::from_min_size(full.min, egui::vec2(side_w, full.height()));
        let main = Rect::from_min_max(egui::pos2(side.max.x, full.min.y), full.max);
        ui.painter().rect_filled(side, CornerRadius::ZERO, pal.chrome);
        ui.painter().vline(side.max.x - 0.5, side.y_range(), egui::Stroke::new(1.0, pal.divider));
        ui.painter().rect_filled(main, CornerRadius::ZERO, pal.panel);

        let mut side_ui = ui.new_child(egui::UiBuilder::new().max_rect(side.shrink2(egui::vec2(0.0, 0.0))).id_salt("sidebar"));
        side_ui.set_clip_rect(side);
        self.sidebar(&mut side_ui);

        let mut main_ui =
            ui.new_child(egui::UiBuilder::new().max_rect(main).id_salt(("page", self.view as u8)).layout(egui::Layout::top_down(egui::Align::Min)));
        main_ui.set_clip_rect(main);
        match self.view {
            View::Chat => self.workbench.ui(&mut main_ui),
            View::Library => self.library.ui(&mut main_ui),
            View::Discover => self.discover.ui(&mut main_ui),
            View::Connect => self.connect.ui(&mut main_ui),
            View::System => self.system.ui(&mut main_ui),
        }
        ui.allocate_rect(full, Sense::hover());
    }
}

/// Ein Eintrag der Seitenleiste. Liefert `true` beim Klick.
fn nav_item(ui: &mut Ui, pal: &Pal, icon: &'static str, label: &str, badge: Option<&str>, selected: bool) -> bool {
    let width = ui.available_width();
    let (outer, resp) = ui.allocate_exact_size(egui::vec2(width, 40.0), Sense::click());
    let rect = outer.shrink2(egui::vec2(10.0, 2.0));
    let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
    let painter = ui.painter();
    if selected {
        painter.rect_filled(rect, CornerRadius::same(8), pal.accent_soft);
        let bar = Rect::from_min_size(egui::pos2(rect.min.x, rect.center().y - 9.0), egui::vec2(3.0, 18.0));
        painter.rect_filled(bar, CornerRadius::same(2), pal.accent);
    } else if resp.hovered() {
        painter.rect_filled(rect, CornerRadius::same(8), pal.hover);
    }
    let ink = if selected { pal.accent_text } else { pal.muted };
    let env = Env::of(ui);
    let icon_rect = Rect::from_center_size(egui::pos2(rect.min.x + 24.0, rect.center().y), Vec2::splat(18.0));
    paint_icon(painter, &env.tokens, env.direction, icon_rect, &kit::icon(icon).color(StyleColor(ink)));
    let font = egui::FontId::proportional(14.0);
    let text_color = if selected { pal.accent_text } else { pal.text };
    painter.text(egui::pos2(rect.min.x + 44.0, rect.center().y), egui::Align2::LEFT_CENTER, label, font, text_color);
    if let Some(b) = badge {
        let galley = painter.layout_no_wrap(b.to_string(), egui::FontId::proportional(11.5), if selected { pal.on_accent } else { pal.muted });
        let w = galley.size().x + 12.0;
        let pill = Rect::from_center_size(egui::pos2(rect.max.x - 10.0 - w / 2.0, rect.center().y), egui::vec2(w.max(22.0), 18.0));
        painter.rect_filled(pill, CornerRadius::same(9), if selected { pal.accent } else { pal.sunken });
        painter.galley(pill.center() - galley.size() / 2.0, galley, pal.text);
    }
    resp.clicked()
}

pub fn backend_name(b: &str) -> &'static str {
    match b {
        "llmcraft" => "LLM Craft",
        "llamacpp" => "llama.cpp",
        "ollama" => "Ollama",
        "lmstudio" => "LM Studio",
        _ => t("other"),
    }
}

/// Das Logo der Marke (der Papagei) als Textur.
fn load_logo(ctx: &Context) -> egui::TextureHandle {
    let img = decode_png(include_bytes!("../../../assets/app-icon/hicolor/128x128/apps/llmcraft.png"))
        .map(|(w, h, rgba)| egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba))
        .unwrap_or_else(|| egui::ColorImage::new([1, 1], vec![egui::Color32::TRANSPARENT]));
    ctx.load_texture("llmcraft-logo", img, egui::TextureOptions::LINEAR)
}

/// Setzt das Fenster-Icon (Titelleiste, Taskleiste unter Linux).
fn set_window_icon(ctx: &Context) {
    if let Some((width, height, rgba)) = decode_png(include_bytes!("../../../assets/app-icon/hicolor/256x256/apps/llmcraft.png")) {
        ctx.send_viewport_cmd(egui::ViewportCommand::Icon(Some(Arc::new(egui::IconData { rgba, width, height }))));
    }
}

fn decode_png(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let mut dec = png::Decoder::new(bytes);
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::ALPHA);
    let mut reader = dec.read_info().ok()?;
    let mut buf = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    buf.truncate(info.buffer_size());
    if info.color_type != png::ColorType::Rgba || info.bit_depth != png::BitDepth::Eight {
        return None;
    }
    Some((info.width, info.height, buf))
}

/// Liest GPU und RAM alle zwei Sekunden in einem eigenen Thread.
/// Gelingt der Thread nicht, bleibt die Anzeige bei „wird gelesen“; der Rest der App läuft weiter.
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
            .status(true, |_| None, |ui, _, app: &mut App| app.status_bar(ui))
            .body(|ui, _, app: &mut App| app.body(ui))
            .show(ui, self);
    }

    fn close_requested(&mut self) -> CloseDecision {
        self.workbench.stop();
        self.connect.stop();
        if let Err(e) = self.core.cmd.settings.flush() {
            eprintln!("LLM Craft could not save its settings: {e}");
        }
        // Geladene Modelle freigeben, gestartete llama-server-Prozesse beenden.
        let engine = self.core.cmd.engine.clone();
        self.core.rt.block_on(async move { engine.shutdown().await });
        CloseDecision::Close
    }
}

/// Ein Badge-Ton: weiche Fläche in der Farbe des Tons.
pub fn soft(tone: Tone) -> craft::theme::variant::Variant {
    craft::theme::variant::Variant::look(craft::theme::variant::Emphasis::Soft, tone)
}

/// Ein Knopf, der `true` liefert, wenn er geklickt wurde.
pub fn button(ui: &mut Ui, label: &str) -> bool {
    Button::new(label.to_string()).show(ui).clicks > 0
}

/// Ein unauffälliger Knopf mit Icon (ohne Rahmen).
pub fn ghost(ui: &mut Ui, icon: &'static str, label: &str) -> bool {
    Button::new(label.to_string()).icon(kit::icon(icon)).variant(craft::theme::variant::Variant::GHOST).show(ui).clicks > 0
}

/// Hervorgehoben, mit Icon.
pub fn primary_icon(ui: &mut Ui, icon: &'static str, label: &str, enabled: bool) -> bool {
    Button::new(label.to_string()).icon(kit::icon(icon)).variant(craft::theme::variant::Variant::PRIMARY).enabled(enabled).show(ui).clicks > 0
}
