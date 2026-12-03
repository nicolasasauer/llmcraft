//! Ein Zeitreihen-Diagramm für den Monitor.
//!
//! Das Craft-Framework hat (noch) kein Liniendiagramm. Dieses hier zeichnet mit
//! dem egui-Painter und nimmt alle Farben aus den Theme-Tokens (`data.series.*`
//! für die Reihen), damit helle, dunkle und kontrastreiche Themes stimmen.
//!
//! Mehrere Diagramme teilen sich eine Zeitachse: Wer über einem Diagramm
//! schwebt, setzt den Zeitpunkt, und alle zeigen dort eine Linie. Das
//! Diagramm unter dem Zeiger zeigt dazu die genauen Werte.

use craft::theme::variant::Tone;
use craft::theme::TypeRole;
use craft::ui::contract::{Gap, Pad, Props as _, Show as _, ShowContainer as _};
use craft::ui::display::{Elide, Shade, Text};
use craft::ui::layout_components::{Row, Stack};
use craft::ui::style::{StyleCx, SurfaceKind};
use egui::{Color32, Pos2, Sense, Stroke, Ui, Vec2};
use llmc_core::human_bytes;

/// Wie Werte einer Achse gelesen werden.
#[derive(Clone, Copy, PartialEq)]
pub enum Unit {
    Percent,
    Bytes,
}

impl Unit {
    pub fn format(self, v: f64) -> String {
        match self {
            Unit::Percent => format!("{v:.0} %"),
            Unit::Bytes => human_bytes(v.max(0.0) as u64),
        }
    }
}

pub struct Series {
    pub name: String,
    /// Index in `data.series.*` (0–7).
    pub color: usize,
    /// Ein Wert je Zeitpunkt; `None`, wo er nicht bekannt war.
    pub values: Vec<Option<f64>>,
    /// Fläche unter der Linie füllen.
    pub fill: bool,
}

/// Farben aus dem Theme, einmal je Bild gelesen.
pub struct Inks {
    pub series: [Color32; 8],
    pub panel: Color32,
    pub border: Color32,
    pub grid: Color32,
    pub muted: Color32,
    pub cursor: Color32,
    pub warn: Color32,
}

fn c32(c: craft::theme::color::Rgba) -> Color32 {
    let [r, g, b, a] = c.0;
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

impl Inks {
    pub fn of(ui: &Ui) -> Self {
        StyleCx::with_root(ui.ctx(), |cx| {
            let c = &cx.tokens.tokens().color;
            Inks {
                series: c.data.series.map(c32),
                panel: c32(c.surface.sunken),
                border: c32(c.line.border),
                grid: c32(c.line.divider),
                muted: c32(c.text.muted),
                cursor: c32(c.overlay.line),
                warn: c32(c.status.warn.solid),
            }
        })
    }
}

pub struct Chart<'a> {
    pub title: &'a str,
    pub unit: Unit,
    /// Zeitpunkte in ms seit 1970, aufsteigend; gleich lang wie die Reihen.
    pub times: &'a [u64],
    pub series: Vec<Series>,
    /// Sichtbarer Zeitraum (von, bis) in ms.
    pub window: (u64, u64),
    /// Obergrenze der y-Achse; ohne sie die größte Zahl der Reihen.
    pub y_max: Option<f64>,
    /// Eine waagrechte Linie, z. B. der gesamte VRAM.
    pub limit: Option<(f64, &'a str)>,
    pub height: f32,
}

/// Lücken über diesem Vielfachen des üblichen Abstands werden nicht verbunden
/// (Pause, Ruhezustand, Aufzeichnung unterbrochen).
const GAP_FACTOR: u64 = 3;

impl Chart<'_> {
    /// Zeichnet das Diagramm. `cursor` ist der gemeinsame Zeitpunkt aller
    /// Diagramme; zurück kommt der Zeitpunkt unter dem Zeiger, falls er über
    /// diesem Diagramm steht.
    pub fn show(self, ui: &mut Ui, inks: &Inks, cursor: Option<u64>, describe_time: &dyn Fn(u64) -> String) -> Option<u64> {
        let mut out = None;
        Stack::new().fill_width().surface(SurfaceKind::Panel).pad(Pad::Roomy).gap(Gap::Stack).id_salt(self.title).show(ui, |ui, _| {
            out = self.plot(ui, inks, cursor, describe_time);
        });
        out
    }

    fn plot(&self, ui: &mut Ui, inks: &Inks, cursor: Option<u64>, describe_time: &dyn Fn(u64) -> String) -> Option<u64> {
        // Kopfzeile: Titel, Legende, aktueller Wert.
        Row::new().fill_width().wrap(true).gap(Gap::Section).show(ui, |ui, _| {
            Text::new(self.title.to_string()).role(TypeRole::BodyStrong).show(ui);
            for (i, s) in self.series.iter().enumerate() {
                let now = s.values.iter().rev().flatten().next().map(|v| self.unit.format(*v)).unwrap_or_else(|| "—".into());
                Row::new().gap(Gap::Item).id_salt(("legend", i)).show(ui, |ui, _| {
                    let (r, _) = ui.allocate_exact_size(Vec2::new(10.0, 10.0), Sense::hover());
                    ui.painter().rect_filled(r, 2.0, inks.series[s.color % 8]);
                    Text::new(format!("{} {now}", s.name)).shade(Shade::Muted).show(ui);
                });
            }
        });

        let width = ui.available_width().max(120.0);
        let (rect, response) = ui.allocate_exact_size(Vec2::new(width, self.height), Sense::hover());
        let summary = self
            .series
            .iter()
            .map(|s| {
                let now = s.values.iter().rev().flatten().next().map(|v| self.unit.format(*v)).unwrap_or_else(|| "unbekannt".into());
                format!("{} {now}", s.name)
            })
            .collect::<Vec<_>>()
            .join(", ");
        let label = format!("{}: {summary}", self.title);
        response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Figure, true, &label));

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, inks.panel);
        painter.rect_stroke(rect, 4.0, Stroke::new(1.0, inks.border), egui::StrokeKind::Inside);

        let plot = rect.shrink2(Vec2::new(6.0, 8.0));
        let (t0, t1) = (self.window.0, self.window.1.max(self.window.0 + 1));
        let max_value = self.series.iter().flat_map(|s| s.values.iter().flatten()).copied().fold(0.0f64, f64::max);
        let y_max = match self.unit {
            Unit::Percent => self.y_max.unwrap_or(100.0),
            Unit::Bytes => self.y_max.unwrap_or(0.0).max(max_value).max(1.0),
        };
        let x_of = |t: u64| plot.left() + (t.saturating_sub(t0) as f32 / (t1 - t0) as f32) * plot.width();
        let y_of = |v: f64| plot.bottom() - ((v / y_max).clamp(0.0, 1.0) as f32) * plot.height();

        // Rasterlinien bei 0, 50 und 100 % der Achse, beschriftet.
        let font = egui::FontId::proportional(11.0);
        for frac in [0.0, 0.5, 1.0] {
            let y = y_of(y_max * frac);
            painter.line_segment([Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)], Stroke::new(1.0, inks.grid));
            if frac > 0.0 {
                painter.text(
                    Pos2::new(plot.left() + 2.0, y + 2.0),
                    egui::Align2::LEFT_TOP,
                    self.unit.format(y_max * frac),
                    font.clone(),
                    inks.muted,
                );
            }
        }
        if let Some((limit, name)) = self.limit {
            let y = y_of(limit);
            painter.line_segment([Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)], Stroke::new(1.0, inks.warn));
            painter.text(Pos2::new(plot.right() - 2.0, y + 2.0), egui::Align2::RIGHT_TOP, name, font.clone(), inks.muted);
        }

        // Üblicher Abstand der Messungen, für die Lückenerkennung.
        let step = self.times.windows(2).map(|w| w[1].saturating_sub(w[0])).filter(|d| *d > 0).min().unwrap_or(1000);
        let first = self.times.partition_point(|t| *t < t0).saturating_sub(1);

        for s in &self.series {
            let color = s.series_color(inks);
            let mut run: Vec<Pos2> = Vec::new();
            let flush = |run: &mut Vec<Pos2>| {
                if run.len() >= 2 {
                    if s.fill {
                        fill_under(&painter, run, plot.bottom(), color.gamma_multiply(0.18));
                    }
                    painter.add(egui::Shape::line(std::mem::take(run), Stroke::new(1.6, color)));
                } else {
                    run.clear();
                }
            };
            let mut last_t: Option<u64> = None;
            for i in first..self.times.len() {
                let t = self.times[i];
                let gap = last_t.is_some_and(|lt| t.saturating_sub(lt) > step * GAP_FACTOR);
                match s.values.get(i).copied().flatten() {
                    Some(v) if !gap => run.push(Pos2::new(x_of(t), y_of(v))),
                    Some(v) => {
                        flush(&mut run);
                        run.push(Pos2::new(x_of(t), y_of(v)));
                    }
                    None => flush(&mut run),
                }
                last_t = Some(t);
            }
            flush(&mut run);
        }

        // Zeiger: Zeitpunkt der nächsten Messung.
        let hovered = response.hover_pos().filter(|p| plot.x_range().contains(p.x)).and_then(|p| {
            let t = t0 as f64 + ((p.x - plot.left()) / plot.width()) as f64 * (t1 - t0) as f64;
            nearest(self.times, t as u64)
        });
        let shown = hovered.or(cursor.and_then(|c| nearest(self.times, c).filter(|i| self.times[*i].abs_diff(c) <= step)));
        if let Some(i) = shown {
            let x = x_of(self.times[i]);
            painter.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], Stroke::new(1.0, inks.cursor));
            for s in &self.series {
                if let Some(v) = s.values.get(i).copied().flatten() {
                    painter.circle_filled(Pos2::new(x, y_of(v)), 3.0, s.series_color(inks));
                }
            }
        }
        if let Some(i) = hovered {
            let t = self.times[i];
            response.on_hover_ui_at_pointer(|ui| {
                ui.label(egui::RichText::new(describe_time(t)).strong());
                for s in &self.series {
                    ui.horizontal(|ui| {
                        let (r, _) = ui.allocate_exact_size(Vec2::new(10.0, 10.0), Sense::hover());
                        ui.painter().rect_filled(r, 2.0, s.series_color(inks));
                        let v = s.values.get(i).copied().flatten().map(|v| self.unit.format(v)).unwrap_or_else(|| "—".into());
                        ui.label(format!("{}: {v}", s.name));
                    });
                }
            });
            return Some(t);
        }
        None
    }
}

impl Series {
    fn series_color(&self, inks: &Inks) -> Color32 {
        inks.series[self.color % 8]
    }
}

/// Index der Messung, die `t` am nächsten liegt.
pub fn nearest(times: &[u64], t: u64) -> Option<usize> {
    if times.is_empty() {
        return None;
    }
    let i = times.partition_point(|x| *x < t);
    let candidates = [i.checked_sub(1), (i < times.len()).then_some(i)];
    candidates.into_iter().flatten().min_by_key(|&j| times[j].abs_diff(t))
}

/// Füllt die Fläche zwischen der Linie und der Grundlinie.
fn fill_under(painter: &egui::Painter, points: &[Pos2], base: f32, color: Color32) {
    let mut mesh = egui::Mesh::default();
    for w in points.windows(2) {
        let i = mesh.vertices.len() as u32;
        for p in [w[0], Pos2::new(w[0].x, base), w[1], Pos2::new(w[1].x, base)] {
            mesh.colored_vertex(p, color);
        }
        mesh.add_triangle(i, i + 1, i + 2);
        mesh.add_triangle(i + 1, i + 3, i + 2);
    }
    painter.add(egui::Shape::mesh(mesh));
}

/// Die Verlaufslinie einer Kachel.
pub struct Spark<'a> {
    pub values: &'a [Option<f64>],
    /// Obergrenze der Achse; ohne sie der größte Wert.
    pub y_max: Option<f64>,
    /// Index in `data.series.*`.
    pub color: usize,
}

/// Eine Kachel der Übersicht: Name, großer Wert, eine Zeile dazu. Die Kacheln
/// einer Reihe teilen sich die Breite. Mit einer Verlaufslinie ist sie ein
/// Schalter für ihr Diagramm; zurück kommt, ob sie geklickt wurde.
pub fn tile(ui: &mut Ui, inks: &Inks, title: &str, value: &str, detail: &str, warn: bool, spark: Option<Spark<'_>>, selected: bool) -> bool {
    let mut clicked = false;
    Stack::new().fill_width().surface(SurfaceKind::Panel).pad(Pad::Roomy).gap(Gap::Tight).id_salt(title).show(ui, |ui, _| {
        Text::new(title.to_string()).role(TypeRole::Label).shade(Shade::Muted).show(ui);
        Text::new(value.to_string()).role(TypeRole::Heading).elide(Elide::End).show(ui);
        let detail = Text::new(detail.to_string()).role(TypeRole::Caption).elide(Elide::End);
        if warn { detail.tone(Tone::Warn) } else { detail.shade(Shade::Muted) }.show(ui);
        let Some(spark) = &spark else { return };
        let color = inks.series[spark.color % 8];
        let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width().max(40.0), 30.0), Sense::hover());
        let line = rect.shrink2(Vec2::new(0.0, 3.0));
        let y_max = spark.y_max.unwrap_or_else(|| spark.values.iter().flatten().copied().fold(0.0, f64::max)).max(1e-9);
        let n = spark.values.len().max(2) as f32 - 1.0;
        let mut run: Vec<Pos2> = Vec::new();
        let painter = ui.painter_at(rect);
        for (i, v) in spark.values.iter().enumerate() {
            match v {
                Some(v) => run.push(Pos2::new(line.left() + i as f32 / n * line.width(), line.bottom() - (v / y_max).clamp(0.0, 1.0) as f32 * line.height())),
                None if run.len() >= 2 => {
                    painter.add(egui::Shape::line(std::mem::take(&mut run), Stroke::new(1.5, color)));
                }
                None => run.clear(),
            }
        }
        if run.len() >= 2 {
            fill_under(&painter, &run, line.bottom(), color.gamma_multiply(0.15));
            painter.add(egui::Shape::line(run, Stroke::new(1.5, color)));
        }
        // Die gewählte Kachel trägt einen Strich in ihrer Farbe.
        let mark = egui::Rect::from_min_max(Pos2::new(rect.left(), rect.bottom() - 2.0), rect.right_bottom());
        painter.rect_filled(mark, 1.0, if selected { color } else { inks.grid });
        let response = ui.interact(ui.min_rect(), ui.scope_id().with("tile"), Sense::click()).on_hover_cursor(egui::CursorIcon::PointingHand);
        response.widget_info(|| egui::WidgetInfo::selected(egui::Role::RadioButton, true, selected, format!("Diagramm {title}")));
        clicked = response.clicked();
    });
    clicked
}

#[cfg(test)]
mod tests {
    use super::nearest;

    #[test]
    fn nearest_sample() {
        let t = [1000, 2000, 3000];
        assert_eq!(nearest(&t, 0), Some(0));
        assert_eq!(nearest(&t, 1400), Some(0));
        assert_eq!(nearest(&t, 1600), Some(1));
        assert_eq!(nearest(&t, 9000), Some(2));
        assert_eq!(nearest(&[], 5), None);
    }
}
