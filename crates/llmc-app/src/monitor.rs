//! Monitor: Auslastung von CPU, GPU, VRAM und RAM als Graphen, dazu wer sie
//! verursacht. Über jedem Graphen zeigt der Zeiger die genauen Werte, und die
//! Prozesstabelle springt auf den Stand dieses Zeitpunkts.
//!
//! Aufzeichnungen sind JSON-Zeilen wie bei `llmcraft-cli monitor --record`;
//! beide Wege schreiben und lesen dasselbe Format.

use crate::app::{button, card, card_with, muted, page, primary, row, soft, Core};
use crate::chart::{tile, Spark, Chart, Inks, Series, Unit};
use craft::behavior::ColumnWidth;
use craft::ui::display::{Elide, Shade};
use craft::ui::layout::{empty_cell, GridFit};
use craft::ui::layout_components::{Grid, Row};
use craft::theme::variant::Tone;
use craft::ui::choice::Segmented;
use craft::ui::contract::{Bind, Entry, Gap, Props as _, Show as _, ShowContainer as _};
use craft::ui::display::{Badge, Text};
use craft::ui::notices::Notice;
use egui::Ui;
use llmc_core::{human_bytes, Fact};
use llmc_hw::{ProcessRole, Sample};
use std::io::Write as _;
use std::path::PathBuf;

// Reihenfarben aus `data.series.*`: Blau für die CPU, Orange für das, was
// auffallen soll (LLM-Prozesse, Überlauf in den System-RAM); kein Rot, das
// als Fehler gelesen würde.
const CPU_INK: usize = 5;
const LLM_INK: usize = 1;
const GPU_INKS: [usize; 4] = [6, 4, 2, 7];
const VRAM_INK: usize = 3;
const SPILL_INK: usize = 1;
const RAM_INK: usize = 4;

/// Messungen im Speicher: 15 Minuten bei einer Messung je Sekunde.
pub const CAPACITY: usize = 900;

/// Eine laufende Aufzeichnung.
pub struct Recorder {
    pub path: PathBuf,
    writer: std::io::BufWriter<std::fs::File>,
    pub count: u64,
    pub error: Option<String>,
}

impl Recorder {
    fn start() -> Result<Self, String> {
        let dir = recordings_dir();
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let path = dir.join(format!("monitor-{}.jsonl", utc_stamp(now_ms())));
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Recorder { path, writer: std::io::BufWriter::new(file), count: 0, error: None })
    }

    /// Hängt eine Messung an. Ein Schreibfehler hält die Aufzeichnung an und
    /// bleibt sichtbar, statt still Messungen zu verlieren.
    pub fn write(&mut self, s: &Sample) {
        if self.error.is_some() {
            return;
        }
        let r = serde_json::to_writer(&mut self.writer, s)
            .map_err(|e| e.to_string())
            .and_then(|_| self.writer.write_all(b"\n").map_err(|e| e.to_string()))
            .and_then(|_| self.writer.flush().map_err(|e| e.to_string()));
        match r {
            Ok(()) => self.count += 1,
            Err(e) => self.error = Some(e),
        }
    }
}

pub fn recordings_dir() -> PathBuf {
    llmc_core::paths::home().join("recordings")
}

fn now_ms() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// `2026-12-02_14-03-07Z` aus ms seit 1970 (UTC, ohne Zeitzonen-Bibliothek).
fn utc_stamp(ms: u64) -> String {
    let secs = ms / 1000;
    let (days, rest) = ((secs / 86_400) as i64, secs % 86_400);
    // Tage seit 1970 → Datum (Howard Hinnant, civil_from_days).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}_{:02}-{:02}-{:02}Z", rest / 3600, rest % 3600 / 60, rest % 60)
}

/// Welches Diagramm groß unter den Kacheln steht.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Metric {
    Cpu,
    Ram,
    Gpu,
    Vram,
}

enum Source {
    Live,
    Recording { name: String, samples: Vec<Sample>, bad: usize },
}

pub struct MonitorView {
    core: Core,
    window_secs: u64,
    metric: Metric,
    /// Gemeinsamer Zeitpunkt unter dem Zeiger (aus dem letzten Bild).
    cursor: Option<u64>,
    source: Source,
    list: Option<Vec<(PathBuf, u64)>>,
    error: Option<String>,
}

/// Die Reihen eines Zeitraums, aus den Messungen gezogen.
struct Extract {
    times: Vec<u64>,
    cpu: Vec<Option<f64>>,
    cpu_llm: Vec<Option<f64>>,
    gpu_names: Vec<String>,
    gpu_util: Vec<Vec<Option<f64>>>,
    primary: Option<String>,
    vram_used: Vec<Option<f64>>,
    vram_shared: Vec<Option<f64>>,
    vram_total: Option<f64>,
    ram_used: Vec<Option<f64>>,
    ram_total: Option<f64>,
}

fn known_f(f: &Fact<f64>) -> Option<f64> {
    f.get().copied()
}

fn known_b(f: &Fact<u64>) -> Option<f64> {
    f.get().map(|v| *v as f64)
}

fn extract<'a>(samples: impl Iterator<Item = &'a Sample> + Clone, from: u64) -> Extract {
    let in_range = samples.filter(move |s| s.unix_ms >= from);
    // GPUs nach dem neuesten Stand; die Inferenz-GPU ist die mit dem meisten VRAM.
    let latest = in_range.clone().last();
    let gpu_names: Vec<String> = latest.map(|s| s.gpus.iter().map(|g| g.gpu.name.clone()).collect()).unwrap_or_default();
    let primary = latest.and_then(|s| {
        s.gpus.iter().max_by_key(|g| g.gpu.vram_total_bytes.get().copied().unwrap_or(0)).map(|g| g.gpu.name.clone())
    });
    let mut x = Extract {
        times: Vec::new(),
        cpu: Vec::new(),
        cpu_llm: Vec::new(),
        gpu_util: vec![Vec::new(); gpu_names.len()],
        gpu_names,
        primary,
        vram_used: Vec::new(),
        vram_shared: Vec::new(),
        vram_total: None,
        ram_used: Vec::new(),
        ram_total: None,
    };
    for s in in_range {
        x.times.push(s.unix_ms);
        x.cpu.push(known_f(&s.cpu.total_percent));
        let llm: Vec<f64> = s.processes.iter().filter(|p| p.role != ProcessRole::Other).filter_map(|p| known_f(&p.cpu_percent)).collect();
        x.cpu_llm.push((!llm.is_empty()).then(|| llm.iter().sum::<f64>().min(100.0)));
        for (i, name) in x.gpu_names.iter().enumerate() {
            x.gpu_util[i].push(s.gpus.iter().find(|g| &g.gpu.name == name).and_then(|g| known_f(&g.utilization_percent)));
        }
        let pg = x.primary.as_ref().and_then(|n| s.gpus.iter().find(|g| &g.gpu.name == n));
        x.vram_used.push(pg.and_then(|g| known_b(&g.gpu.vram_used_bytes)));
        x.vram_shared.push(pg.and_then(|g| known_b(&g.gpu.shared_used_bytes)));
        if let Some(t) = pg.and_then(|g| known_b(&g.gpu.vram_total_bytes)) {
            x.vram_total = Some(t);
        }
        let total = known_b(&s.memory.total_bytes);
        let avail = known_b(&s.memory.available_bytes);
        x.ram_used.push(total.zip(avail).map(|(t, a)| (t - a).max(0.0)));
        if total.is_some() {
            x.ram_total = total;
        }
    }
    x
}

impl MonitorView {
    pub fn new(core: Core) -> Self {
        MonitorView { core, window_secs: 300, metric: Metric::Cpu, cursor: None, source: Source::Live, list: None, error: None }
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        let inks = Inks::of(ui);
        page(ui, |ui| self.content(ui, &inks));
    }

    fn content(&mut self, ui: &mut Ui, inks: &Inks) {
        {
            self.toolbar(ui);
            if let Some(e) = &self.error {
                Notice::new(Tone::Bad, e.clone()).show(ui);
            }
            self.recordings_list(ui);

            // Daten: live aus dem Ringpuffer oder aus einer Aufzeichnung.
            let (x, latest, at_cursor, window, live) = match &self.source {
                Source::Live => {
                    let from = now_ms().saturating_sub(self.window_secs * 1000);
                    let cursor = self.cursor;
                    let (x, latest, at_cursor) = self.core.monitor.with_history(|h| {
                        let x = extract(h.iter(), from);
                        let at = cursor.and_then(|c| crate::chart::nearest(&x.times, c)).and_then(|i| {
                            let t = x.times[i];
                            h.iter().find(|s| s.unix_ms == t).cloned()
                        });
                        (x, h.back().cloned(), at)
                    });
                    let end = latest.as_ref().map(|s| s.unix_ms).unwrap_or_else(now_ms);
                    (x, latest, at_cursor, (end.saturating_sub(self.window_secs * 1000), end), true)
                }
                Source::Recording { samples, .. } => {
                    let x = extract(samples.iter(), 0);
                    let at = self
                        .cursor
                        .and_then(|c| crate::chart::nearest(&x.times, c))
                        .and_then(|i| samples.iter().find(|s| s.unix_ms == x.times[i]).cloned());
                    let window = (x.times.first().copied().unwrap_or(0), x.times.last().copied().unwrap_or(1));
                    (x, samples.last().cloned(), at, window, false)
                }
            };

            let Some(latest) = latest else {
                card(ui, "", |ui| muted(ui, "Erste Messung läuft …"));
                return;
            };
            self.tiles(ui, inks, &latest, &x);

            let start = window.0;
            let describe = move |t: u64| {
                if live {
                    let ago = window.1.saturating_sub(t) / 1000;
                    if ago == 0 { "jetzt".to_string() } else { format!("vor {}:{:02}", ago / 60, ago % 60) }
                } else {
                    let s = t.saturating_sub(start) / 1000;
                    format!("{}:{:02} nach Beginn", s / 60, s % 60)
                }
            };
            // Ein Diagramm, groß: das der gewählten Kachel.
            let h = 240.0;
            let vram_title = format!("Grafikspeicher · {}", x.primary.clone().unwrap_or_else(|| "keine GPU".into()));
            let chart = match self.metric {
                Metric::Cpu => {
                    let mut cpu = vec![Series { name: "gesamt".into(), color: CPU_INK, values: x.cpu.clone(), fill: true }];
                    if x.cpu_llm.iter().any(Option::is_some) {
                        cpu.push(Series { name: "LLM-Prozesse".into(), color: LLM_INK, values: x.cpu_llm.clone(), fill: false });
                    }
                    Chart { title: "CPU", unit: Unit::Percent, times: &x.times, series: cpu, window, y_max: None, limit: None, height: h }
                }
                Metric::Gpu => {
                    let gpu: Vec<Series> = x
                        .gpu_names
                        .iter()
                        .enumerate()
                        .map(|(i, n)| Series { name: n.clone(), color: GPU_INKS[i % GPU_INKS.len()], values: x.gpu_util[i].clone(), fill: x.gpu_names.len() == 1 })
                        .collect();
                    Chart { title: "GPU-Last", unit: Unit::Percent, times: &x.times, series: gpu, window, y_max: None, limit: None, height: h }
                }
                Metric::Vram => Chart {
                    title: &vram_title,
                    unit: Unit::Bytes,
                    times: &x.times,
                    series: vec![
                        Series { name: "VRAM".into(), color: VRAM_INK, values: x.vram_used.clone(), fill: true },
                        Series { name: "im System-RAM".into(), color: SPILL_INK, values: x.vram_shared.clone(), fill: false },
                    ],
                    window,
                    y_max: x.vram_total,
                    limit: x.vram_total.map(|t| (t, "gesamt")),
                    height: h,
                },
                Metric::Ram => Chart {
                    title: "Arbeitsspeicher",
                    unit: Unit::Bytes,
                    times: &x.times,
                    series: vec![Series { name: "belegt".into(), color: RAM_INK, values: x.ram_used.clone(), fill: true }],
                    window,
                    y_max: x.ram_total,
                    limit: None,
                    height: h,
                },
            };
            let hover = chart.show(ui, inks, self.cursor, &describe);
            if hover != self.cursor {
                self.cursor = hover;
                ui.ctx().request_repaint();
            }

            let (shown, when) = match &at_cursor {
                Some(s) => (s, format!("Stand {}", describe(s.unix_ms))),
                None => (&latest, if live { "aktuell".to_string() } else { "Ende der Aufzeichnung".to_string() }),
            };
            card_with(
                ui,
                "Wer verbraucht was",
                |ui| muted(ui, when.clone()),
                |ui| {
                    process_table(ui, shown);
                    if let Some(n) = &shown.note {
                        Text::new(n.clone()).role(craft::theme::TypeRole::Caption).shade(Shade::Faint).show(ui);
                    }
                },
            );
        }
    }

    fn toolbar(&mut self, ui: &mut Ui) {
        Row::new().fill_width().wrap(true).gap(Gap::Item).show(ui, |ui, _| {
            match &self.source {
                Source::Live => {
                    let entries = [Entry::new(60u64, "1 min"), Entry::new(300u64, "5 min"), Entry::new(900u64, "15 min")];
                    Segmented::new("Zeitraum", Bind::bound(&mut self.window_secs), &entries).show(ui);
                }
                Source::Recording { name, samples, bad } => {
                    let span = match (samples.first(), samples.last()) {
                        (Some(a), Some(b)) => (b.unix_ms - a.unix_ms) / 1000,
                        _ => 0,
                    };
                    let skipped = if *bad > 0 { format!(", {bad} Zeilen unlesbar") } else { String::new() };
                    Badge::new(format!("Aufzeichnung {name}: {} Messungen, {}:{:02}{skipped}", samples.len(), span / 60, span % 60))
                        .variant(soft(Tone::Accent))
                        .show(ui);
                    if button(ui, "Zurück zu live") {
                        self.source = Source::Live;
                        self.cursor = None;
                    }
                }
            }
            let mut rec = self.core.recorder.lock();
            match rec.as_ref() {
                Some(r) => {
                    let name = r.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    match &r.error {
                        Some(e) => Badge::new("Aufzeichnung angehalten").variant(soft(Tone::Bad)).tooltip(format!("{name}: {e}")).show(ui),
                        None => Badge::new(format!("zeichnet auf · {} Messungen", r.count))
                            .variant(soft(Tone::Bad))
                            .tooltip(r.path.display().to_string())
                            .show(ui),
                    };
                    if button(ui, "Aufzeichnung beenden") {
                        *rec = None;
                        self.list = None;
                    }
                }
                None => {
                    if primary(ui, "Aufzeichnen", true) {
                        match Recorder::start() {
                            Ok(r) => {
                                *rec = Some(r);
                                self.error = None;
                            }
                            Err(e) => self.error = Some(format!("Aufzeichnung nicht möglich: {e}")),
                        }
                    }
                }
            }
            drop(rec);
            let label = if self.list.is_some() { "Aufzeichnungen ausblenden" } else { "Aufzeichnungen …" };
            if button(ui, label) {
                self.list = match self.list {
                    Some(_) => None,
                    None => Some(list_recordings()),
                };
            }
        });
    }

    fn recordings_list(&mut self, ui: &mut Ui) {
        let Some(list) = &self.list else { return };
        let mut open = None;
        card(ui, "Aufzeichnungen", |ui| {
            if list.is_empty() {
                muted(ui, format!("Noch keine Aufzeichnungen in {}", recordings_dir().display()));
            }
            for (path, size) in list {
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                row(
                    ui,
                    ("recording", &name),
                    |ui| {
                        Text::new(name.clone()).elide(Elide::Middle).show(ui);
                        muted(ui, human_bytes(*size));
                    },
                    |ui| {
                        if button(ui, "Öffnen") {
                            open = Some(path.clone());
                        }
                    },
                );
            }
        });
        if let Some(path) = open {
            match std::fs::read_to_string(&path) {
                Ok(text) => {
                    let (samples, bad) = llmc_hw::read_recording(&text);
                    if samples.is_empty() {
                        self.error = Some(format!("{} enthält keine lesbaren Messungen", path.display()));
                    } else {
                        let name = path.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                        self.source = Source::Recording { name, samples, bad };
                        self.cursor = None;
                        self.error = None;
                        self.list = None;
                    }
                }
                Err(e) => self.error = Some(format!("{}: {e}", path.display())),
            }
        }
    }

    fn tiles(&mut self, ui: &mut Ui, inks: &Inks, s: &Sample, x: &Extract) {
        let gpu = s.gpus.iter().max_by_key(|g| g.gpu.vram_total_bytes.get().copied().unwrap_or(0));
        let pct = |f: &Fact<f64>| f.show(|v| format!("{v:.0} %"));
        let ram_used = known_b(&s.memory.total_bytes).zip(known_b(&s.memory.available_bytes)).map(|(t, a)| t - a);
        let llm: Vec<_> = s.processes.iter().filter(|p| p.role != ProcessRole::Other).collect();
        let llm_vram: u64 = llm.iter().filter_map(|p| p.vram_bytes.get()).sum();
        let llm_cpu: f64 = llm.iter().filter_map(|p| p.cpu_percent.get()).sum();
        let vram = gpu.map(|g| &g.gpu);
        let vram_full = vram
            .and_then(|g| g.vram_used_bytes.get().zip(g.vram_total_bytes.get()))
            .is_some_and(|(u, t)| *t > 0 && *u as f64 / *t as f64 >= 0.9);
        let spill = vram.and_then(|g| g.shared_used_bytes.get().copied()).unwrap_or(0);
        // Die Last der Inferenz-GPU, wie die Kachel sie nennt.
        let gpu_util = x.primary.as_ref().and_then(|n| x.gpu_names.iter().position(|g| g == n)).map(|i| x.gpu_util[i].as_slice()).unwrap_or(&[]);
        let current = self.metric;
        let mut pick = None;
        Row::new().fill_width().gap(Gap::Section).show(ui, |ui, _| {
            let spark = |values, y_max, color| Some(Spark { values, y_max, color });
            if tile(ui, inks, "CPU", &pct(&s.cpu.total_percent), &format!("{} logische Kerne", s.cpu.logical_cores), false, spark(&x.cpu, Some(100.0), CPU_INK), current == Metric::Cpu) {
                pick = Some(Metric::Cpu);
            }
            if tile(
                ui,
                inks,
                "Arbeitsspeicher",
                &ram_used.map(|u| human_bytes(u as u64)).unwrap_or_else(|| "—".into()),
                &format!("von {}", s.memory.total_bytes.show(|b| human_bytes(*b))),
                false,
                spark(&x.ram_used, x.ram_total, RAM_INK),
                current == Metric::Ram,
            ) {
                pick = Some(Metric::Ram);
            }
            match gpu {
                Some(g) => {
                    if tile(ui, inks, "GPU-Last", &pct(&g.utilization_percent), &g.gpu.name, false, spark(gpu_util, Some(100.0), GPU_INKS[0]), current == Metric::Gpu) {
                        pick = Some(Metric::Gpu);
                    }
                    let detail = if vram_full && spill >= 256 << 20 {
                        format!("fast voll, {} im System-RAM", human_bytes(spill))
                    } else {
                        format!("von {}", g.gpu.vram_total_bytes.show(|b| human_bytes(*b)))
                    };
                    if tile(
                        ui,
                        inks,
                        "VRAM",
                        &g.gpu.vram_used_bytes.show(|b| human_bytes(*b)),
                        &detail,
                        vram_full && spill >= 256 << 20,
                        spark(&x.vram_used, x.vram_total, VRAM_INK),
                        current == Metric::Vram,
                    ) {
                        pick = Some(Metric::Vram);
                    }
                }
                None => {
                    tile(ui, inks, "GPU", "—", "keine erkannt", false, None, false);
                }
            }
            tile(
                ui,
                inks,
                "LLM-Prozesse",
                &human_bytes(llm_vram),
                &format!("VRAM · {:.0} % CPU · {} {}", llm_cpu, llm.len(), if llm.len() == 1 { "Programm" } else { "Programme" }),
                false,
                None,
                false,
            );
        });
        if let Some(metric) = pick {
            self.metric = metric;
        }
    }
}

fn list_recordings() -> Vec<(PathBuf, u64)> {
    let mut v: Vec<(PathBuf, u64)> = std::fs::read_dir(recordings_dir())
        .map(|d| {
            d.flatten()
                .filter(|e| e.path().extension().is_some_and(|x| x == "jsonl"))
                .map(|e| (e.path(), e.metadata().map(|m| m.len()).unwrap_or(0)))
                .collect()
        })
        .unwrap_or_default();
    // Die Dateinamen tragen Datum und Uhrzeit; neueste zuerst.
    v.sort_by(|a, b| b.0.cmp(&a.0));
    v
}

/// Programm und Rolle so breit wie ihr Inhalt, die Zahlen in festen Spalten,
/// damit sie nicht springen, wenn sich ein Wert ändert.
const PROCESS_COLUMNS: [ColumnWidth; 8] = [
    ColumnWidth::Content,
    ColumnWidth::Fixed(96.0),
    ColumnWidth::Fixed(64.0),
    ColumnWidth::Fixed(64.0),
    ColumnWidth::Fixed(96.0),
    ColumnWidth::Fixed(120.0),
    ColumnWidth::Fixed(96.0),
    ColumnWidth::Fixed(72.0),
];

fn process_table(ui: &mut Ui, s: &Sample) {
    if s.processes.is_empty() {
        muted(ui, "Keine Werte je Prozess.");
        return;
    }
    let pct = |f: &Fact<f64>| f.show(|v| format!("{v:.0} %"));
    let bytes = |f: &Fact<u64>| f.show(|b| human_bytes(*b));
    Grid::new(&PROCESS_COLUMNS).fit(GridFit::Fixed).gap(Gap::Stack).show(ui, |ui, _| {
        for h in ["Programm", "Rolle", "CPU", "GPU", "VRAM", "im System-RAM", "RAM", "PID"] {
            Text::new(h).role(craft::theme::TypeRole::Label).shade(Shade::Muted).show(ui);
        }
        for (r, p) in s.processes.iter().enumerate() {
            let name = if p.count > 1 { format!("{} ({})", p.name, p.count) } else { p.name.clone() };
            Text::new(name).role(craft::theme::TypeRole::BodyStrong).id_salt((r, "name")).show(ui);
            match p.role {
                ProcessRole::Llmcraft => {
                    Badge::new("LLM Craft").variant(soft(Tone::Good)).id_salt((r, "role")).show(ui);
                }
                ProcessRole::Inference => {
                    Badge::new("Inferenz").variant(soft(Tone::Warn)).id_salt((r, "role")).show(ui);
                }
                ProcessRole::Other => empty_cell(ui),
            }
            for (c, (v, note)) in [
                (pct(&p.cpu_percent), &p.cpu_percent.note),
                (pct(&p.gpu_percent), &p.gpu_percent.note),
                (bytes(&p.vram_bytes), &p.vram_bytes.note),
                (bytes(&p.shared_bytes), &p.shared_bytes.note),
                (bytes(&p.ram_bytes), &p.ram_bytes.note),
            ]
            .into_iter()
            .enumerate()
            {
                let cell = Text::new(v).id_salt((r, c));
                match note {
                    Some(n) => cell.tooltip(n.clone()).show(ui),
                    None => cell.show(ui),
                };
            }
            Text::new(p.pid.to_string()).shade(Shade::Faint).id_salt((r, "pid")).show(ui);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::utc_stamp;

    #[test]
    fn stamps_in_utc() {
        assert_eq!(utc_stamp(0), "1970-01-01_00-00-00Z");
        // 2026-12-02 14:03:07 UTC
        assert_eq!(utc_stamp(1_796_220_187_000), "2026-12-02_14-03-07Z");
        assert_eq!(utc_stamp(951_782_400_000), "2000-02-29_00-00-00Z");
    }
}
