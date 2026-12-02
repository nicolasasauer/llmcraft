//! Bausteine der Oberfläche, die das Craft-Framework so nicht fertig hat:
//! Farben aus dem aktiven Theme, Karten, Seitenköpfe, Chips, Messbalken und
//! leere Zustände. Alle Farben kommen aus den Theme-Tokens, damit Hell, Dunkel
//! und hoher Kontrast stimmen.

use craft::behavior::cursor::IconId;
use craft::ui::contract::Show as _;
use craft::ui::display::{Icon, Text};
use craft::ui::primitives::IconSpec;
use craft::ui::runtime::env::Env;
use egui::{Color32, CornerRadius, Frame, Margin, Rect, Sense, Stroke, Ui, Vec2};

/// Abstände und Rundungen der App.
pub const RADIUS: u8 = 10;
pub const GAP: f32 = 12.0;
pub const PAGE_PAD: i8 = 24;

fn c32(c: craft::theme::Rgba) -> Color32 {
    let [r, g, b, a] = c.0;
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

/// Die Farben des aktiven Themes, wie die App sie braucht.
#[derive(Clone, Copy)]
pub struct Pal {
    pub panel: Color32,
    pub raised: Color32,
    pub sunken: Color32,
    pub chrome: Color32,
    pub border: Color32,
    pub divider: Color32,
    pub text: Color32,
    pub muted: Color32,
    pub faint: Color32,
    pub hover: Color32,
    pub accent: Color32,
    pub accent_soft: Color32,
    pub accent_text: Color32,
    pub on_accent: Color32,
    pub good: Color32,
    pub warn: Color32,
    pub bad: Color32,
}

impl Pal {
    pub fn of(ui: &Ui) -> Pal {
        let env = Env::of(ui);
        let c = &env.tokens.tokens().color;
        Pal {
            panel: c32(c.surface.panel),
            raised: c32(c.surface.raised),
            sunken: c32(c.surface.sunken),
            chrome: c32(c.surface.chrome),
            border: c32(c.line.border),
            divider: c32(c.line.divider),
            text: c32(c.text.normal),
            muted: c32(c.text.muted),
            faint: c32(c.text.faint),
            hover: c32(c.state.hover),
            accent: c32(c.accent.solid),
            accent_soft: c32(c.accent.soft),
            accent_text: c32(c.accent.text),
            on_accent: c32(c.text.on_accent),
            good: c32(c.status.good.solid),
            warn: c32(c.status.warn.solid),
            bad: c32(c.status.bad.solid),
        }
    }
}

/// Ein Icon aus dem Katalog der Suite oder den eigenen der App.
pub fn icon(name: &'static str) -> IconSpec<'static> {
    IconSpec::svg(IconId::new(name))
}

/// Zeigt ein Icon.
pub fn show_icon(ui: &mut Ui, name: &'static str) {
    Icon::new(icon(name)).show(ui);
}

/// Eine Karte: erhabene Fläche mit Rand und runden Ecken.
pub fn card<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    let pal = Pal::of(ui);
    Frame::new()
        .fill(pal.raised)
        .stroke(Stroke::new(1.0, pal.border))
        .corner_radius(CornerRadius::same(RADIUS))
        .inner_margin(Margin::same(16))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner
}

/// Eine flache, eingelassene Fläche (für Gruppen in Karten, Code, Denkschritte).
pub fn well<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    let pal = Pal::of(ui);
    Frame::new()
        .fill(pal.sunken)
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner
}

/// Der Kopf einer Seite: Titel und Untertitel links, Aktionen rechts.
pub fn page_header(ui: &mut Ui, title: &str, subtitle: &str, actions_w: f32, actions: impl FnOnce(&mut Ui)) {
    ui.horizontal(|ui| {
        let w = (ui.available_width() - actions_w).max(160.0);
        ui.allocate_ui_with_layout(egui::vec2(w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
            ui.set_min_width(w);
            Text::new(title.to_string()).role(craft::theme::TypeRole::Display).show(ui);
            if !subtitle.is_empty() {
                Text::new(subtitle.to_string()).shade(craft::ui::display::Shade::Muted).show(ui);
            }
        });
        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| actions(ui));
    });
    ui.add_space(GAP * 1.5);
}

/// Eine Abschnittsüberschrift in einer Seite.
pub fn section_title(ui: &mut Ui, title: &str) {
    ui.add_space(4.0);
    Text::new(title.to_string()).role(craft::theme::TypeRole::Heading).show(ui);
    ui.add_space(6.0);
}

/// Ein kleiner Chip: Kennwert eines Modells, ohne Interaktion. Als eine
/// Fläche gezeichnet, damit er in umbrechenden Zeilen sauber umbricht.
pub fn chip(ui: &mut Ui, text: impl Into<String>) {
    let pal = Pal::of(ui);
    let galley = ui.painter().layout_no_wrap(text.into(), egui::FontId::proportional(11.5), pal.muted);
    let size = galley.size() + egui::vec2(16.0, 6.0);
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(255), pal.sunken);
    ui.painter().rect_stroke(rect, CornerRadius::same(255), Stroke::new(1.0, pal.divider), egui::StrokeKind::Inside);
    ui.painter().galley(rect.center() - galley.size() / 2.0, galley, pal.muted);
}

/// Eine feine Trennlinie in der Farbe des Themes.
pub fn divider(ui: &mut Ui) {
    let pal = Pal::of(ui);
    ui.add_space(2.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 1.0), Sense::hover());
    ui.painter().hline(rect.x_range(), rect.center().y, Stroke::new(1.0, pal.divider));
    ui.add_space(2.0);
}

/// Malt ein Icon in ein Rechteck, in einer Farbe.
pub fn paint_icon_in(ui: &Ui, rect: Rect, name: &'static str, color: Color32) {
    let env = Env::of(ui);
    craft::ui::primitives::paint_icon(ui.painter(), &env.tokens, env.direction, rect, &icon(name).color(craft::ui::style::StyleColor(color)));
}

/// Ein Punkt in der Farbe eines Zustands.
pub fn dot(ui: &mut Ui, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
    ui.painter().circle_filled(rect.center(), 4.0, color);
}

/// Ein Messbalken mit Beschriftung: `used` von `total`, gefärbt nach Füllstand.
pub fn meter(ui: &mut Ui, label: &str, value: &str, fraction: Option<f32>) {
    let pal = Pal::of(ui);
    ui.horizontal(|ui| {
        Text::new(label.to_string()).role(craft::theme::TypeRole::Label).show(ui);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            Text::new(value.to_string()).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
        });
    });
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 6.0), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(3), pal.sunken);
    if let Some(f) = fraction {
        let f = f.clamp(0.0, 1.0);
        let color = if f > 0.92 {
            pal.bad
        } else if f > 0.75 {
            pal.warn
        } else {
            pal.accent
        };
        let fill = Rect::from_min_size(rect.min, egui::vec2(rect.width() * f, rect.height()));
        ui.painter().rect_filled(fill, CornerRadius::same(3), color);
    }
}

/// Ein leerer Zustand: großes Icon, Titel, Erklärung, darunter eigene Inhalte.
pub fn empty_state(ui: &mut Ui, icon_name: &'static str, title: &str, text: &str, extra: impl FnOnce(&mut Ui)) {
    let pal = Pal::of(ui);
    ui.vertical_centered(|ui| {
        ui.add_space(48.0);
        let (rect, _) = ui.allocate_exact_size(Vec2::splat(64.0), Sense::hover());
        ui.painter().circle_filled(rect.center(), 32.0, pal.accent_soft);
        paint_icon_in(ui, Rect::from_center_size(rect.center(), Vec2::splat(28.0)), icon_name, pal.accent_text);
        ui.add_space(14.0);
        Text::new(title.to_string()).role(craft::theme::TypeRole::Title).show(ui);
        ui.add_space(4.0);
        ui.allocate_ui(egui::vec2(ui.available_width().min(460.0), 0.0), |ui| {
            ui.vertical_centered(|ui| {
                Text::new(text.to_string()).shade(craft::ui::display::Shade::Muted).show(ui);
            });
        });
        ui.add_space(16.0);
        extra(ui);
    });
}

/// Eine Fläche, die man anklicken kann: hebt sich beim Überfahren ab.
pub fn clickable_frame(ui: &mut Ui, selected: bool, add: impl FnOnce(&mut Ui)) -> egui::Response {
    let pal = Pal::of(ui);
    let id = ui.next_auto_id();
    let hovered = ui.ctx().read_response(id).is_some_and(|r| r.hovered());
    let fill = if selected {
        pal.accent_soft
    } else if hovered {
        pal.hover
    } else {
        Color32::TRANSPARENT
    };
    let inner = Frame::new().fill(fill).corner_radius(CornerRadius::same(8)).inner_margin(Margin::symmetric(10, 8)).show(ui, |ui| {
        ui.set_width(ui.available_width());
        add(ui)
    });
    ui.interact(inner.response.rect, id, Sense::click()).on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Kürzt lange Namen in der Mitte, damit Anfang und Ende lesbar bleiben.
pub fn ellipsize_middle(s: &str, max: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max {
        return s.to_string();
    }
    let keep = max.saturating_sub(1) / 2;
    let head: String = chars.iter().take(keep).collect();
    let tail: String = chars.iter().skip(chars.len() - keep).collect();
    format!("{head}…{tail}")
}

/// Zahlen wie 1 234 567 lesbar: 1,2 Mio., 12 345.
pub fn human_count(n: u64) -> String {
    if n >= 1_000_000 {
        llmc_l10n::f("{n} million", &[("n", &decimal(n as f64 / 1_000_000.0, 1))])
    } else if n >= 10_000 {
        llmc_l10n::f("{n} thousand", &[("n", &(n / 1000).to_string())])
    } else {
        n.to_string()
    }
}

/// Eine Zahl mit Nachkommastellen, mit dem Dezimalzeichen der Oberflächensprache.
pub fn decimal(value: f64, places: usize) -> String {
    let s = format!("{value:.places$}");
    if llmc_l10n::language().starts_with("de") { s.replace('.', ",") } else { s }
}
