//! Das Fenster: links die Seitenleiste mit Marke, Bereichen und
//! Hardware-Anzeige, rechts der gewählte Bereich, unten die Statusleiste.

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
use craft::ui::shell::app::ShellApp;
use craft::ui::shell::embed::CloseDecision;
use craft::ui::shell::AppShell;
use craft::ui::style::StyleColor;
use egui::{Context, CornerRadius, Rect, Sense, Ui, Vec2};
use llmc_core::human_bytes;
use llmc_engine::{BackendHealth, Engine, ListResult};
use llmc_hw::{GpuReport, Memory};
use std::sync::Arc;
use std::time::Duration;

/// Die Farbe von LLM Craft: das Feld hinter dem Raben.
pub const BRAND: [u8; 4] = [0x2c, 0x7a, 0x87, 0xff];

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum View {
    #[default]
    Chat,
    Library,
    Discover,
    System,
}

impl View {
    const ALL: [View; 4] = [View::Chat, View::Library, View::Discover, View::System];

    fn label(self) -> &'static str {
        match self {
            View::Chat => "Chat",
            View::Library => "Bibliothek",
            View::Discover => "Entdecken",
            View::System => "System",
        }
    }

    fn icon(self) -> &'static str {
        match self {
            View::Chat => "note",
            View::Library => "layers",
            View::Discover => "globe",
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
    pub engine: Arc<Engine>,
    pub hub: llmc_hub::Hub,
    pub models: Shared<Loadable<ListResult>>,
    pub health: Shared<Loadable<Vec<BackendHealth>>>,
    pub hw: Shared<Option<Hardware>>,
    pub request: Shared<Request>,
    /// Beispieldaten statt echter Backends (`LLMCRAFT_DEMO=1`), für Screenshots.
    pub demo: bool,
}

impl Core {
    /// Liest die Modelle aller Backends neu.
    pub fn refresh_models(&self) {
        if self.demo {
            return;
        }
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
        if self.demo {
            return;
        }
        let (engine, health, ctx) = (self.engine.clone(), self.health.clone(), self.ctx.clone());
        health.set(Loadable::Loading);
        self.rt.spawn(async move {
            let h = engine.health().await;
            health.set(Loadable::Ready(h));
            ctx.request_repaint();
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
    workbench: Workbench,
    system: System,
    logo: Option<egui::TextureHandle>,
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
        let demo = std::env::var("LLMCRAFT_DEMO").is_ok_and(|v| v == "1");
        let core = Core {
            ctx: ctx.clone(),
            rt,
            engine: Arc::new(Engine::with_defaults()),
            hub: llmc_hub::Hub::new(),
            models: Shared::default(),
            health: Shared::default(),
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
                Text::new("Lokale Sprachmodelle").role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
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
        kit::well(ui, |ui| {
            match hw.as_ref() {
                Some(h) => {
                    match h.gpus.primary() {
                        Some(g) => {
                            let total = g.vram_total_bytes.get().copied();
                            let used = g.vram_used_bytes.get().copied();
                            let (value, frac) = match (used, total) {
                                (Some(u), Some(t)) => (format!("{} / {}", human_bytes(u), human_bytes(t)), Some(u as f32 / t.max(1) as f32)),
                                _ => (g.vram_used_bytes.show(|b| human_bytes(*b)), None),
                            };
                            kit::meter(ui, "Grafikspeicher", &value, frac);
                            Text::new(kit::ellipsize_middle(&g.name, 30)).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Faint).show(ui);
                        }
                        None => {
                            kit::meter(ui, "Grafikspeicher", "keine GPU", None);
                        }
                    }
                    ui.add_space(8.0);
                    let total = h.memory.total_bytes.get().copied();
                    let avail = h.memory.available_bytes.get().copied();
                    let (value, frac) = match (avail, total) {
                        (Some(a), Some(t)) => (format!("{} frei", human_bytes(a)), Some(1.0 - a as f32 / t.max(1) as f32)),
                        _ => (h.memory.available_bytes.show(|b| human_bytes(*b)), None),
                    };
                    kit::meter(ui, "Arbeitsspeicher", &value, frac);
                }
                None => {
                    Text::new("Hardware wird gelesen …").shade(craft::ui::display::Shade::Muted).show(ui);
                }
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
                            (Some(v), _) if b.reachable => format!("{} {v} bereit", backend_name(b.backend)),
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
                    Text::new("Backends werden geprüft …").role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
                }
            }

            // Rechts: laufender Download, Warnung bei ausgelagertem VRAM
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_space(6.0);
                if let Some((label, frac)) = self.discover.active_download() {
                    ui.allocate_ui(egui::vec2(120.0, 14.0), |ui| {
                        craft::ui::display::Progress::new(frac).show(ui);
                    });
                    Text::new(format!("{} · {:.0} %", kit::ellipsize_middle(&label, 36), frac * 100.0)).role(craft::theme::TypeRole::Caption).show(ui);
                    ui.add_space(12.0);
                }
                let hw = self.core.hw.get();
                if let Some(g) = hw.as_ref().and_then(|h| h.gpus.primary().cloned()) {
                    if let (Some(&shared), Some(&t)) = (g.shared_used_bytes.get(), g.vram_total_bytes.get()) {
                        if shared >= 1 << 30 && t >= 2 << 30 {
                            Badge::new(format!("{} VRAM im System-RAM", human_bytes(shared)))
                                .variant(soft(Tone::Warn))
                                .tooltip("Reicht der Grafikspeicher nicht, legt der Treiber den Rest im Arbeitsspeicher ab. Ein Modell dort ist deutlich langsamer.")
                                .show(ui);
                        }
                    }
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

        let mut main_ui = ui.new_child(egui::UiBuilder::new().max_rect(main).id_salt(("page", self.view as u8)).layout(egui::Layout::top_down(egui::Align::Min)));
        main_ui.set_clip_rect(main);
        match self.view {
            View::Chat => self.workbench.ui(&mut main_ui),
            View::Library => self.library.ui(&mut main_ui),
            View::Discover => self.discover.ui(&mut main_ui),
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
        "llamacpp" => "llama.cpp",
        "ollama" => "Ollama",
        "lmstudio" => "LM Studio",
        _ => "anderes",
    }
}

/// Das Logo der Marke (der Rabe) als Textur.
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
fn spawn_hardware_watch(hw: Shared<Option<Hardware>>, ctx: Context) {
    std::thread::Builder::new()
        .name("llmcraft-hw".into())
        .spawn(move || loop {
            hw.set(Some(Hardware { gpus: llmc_hw::gpus(), memory: llmc_hw::memory() }));
            ctx.request_repaint();
            std::thread::sleep(Duration::from_secs(2));
        })
        .expect("Hardware-Thread");
}

impl ShellApp for App {
    fn frame_input(&mut self) -> FrameInput {
        FrameInput::new(self.env.clone())
    }

    fn ui(&mut self, ui: &mut Ui) {
        AppShell::new(WindowKey::main())
            .status(true, |_| None, |ui, _, app: &mut App| app.status_bar(ui))
            .body(|ui, _, app: &mut App| app.body(ui))
            .show(ui, self);
    }

    fn close_requested(&mut self) -> CloseDecision {
        // Gestartete llama-server-Prozesse beenden.
        let engine = self.core.engine.clone();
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
