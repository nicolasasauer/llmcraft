//! Monitor: Auslastung von CPU, GPU, VRAM und RAM als Graphen, dazu wer sie
//! verursacht. Über jedem Graphen zeigt der Zeiger die genauen Werte, und die
//! Prozesstabelle springt auf den Stand dieses Zeitpunkts.
//!
//! Aufzeichnungen sind JSON-Zeilen wie bei `llmcraft-cli monitor --record`;
//! beide Wege schreiben und lesen dasselbe Format.

use crate::app::{button, primary, soft, Core};
use crate::chart::{tile, Chart, Inks, Series, Unit};
use craft::theme::variant::Tone;
use craft::ui::choice::Segmented;
use craft::ui::contract::{Bind, Entry, Props as _, Show as _};
use craft::ui::display::{Badge, Text};
use craft::ui::notices::Notice;
use egui::Ui;
use llmc_core::{human_bytes, Fact};
use llmc_hw::{ProcessRole, Sample};
use std::io::Write as _;
use std::path::PathBuf;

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

enum Source {
    Live,
    Recording { name: String, samples: Vec<Sample>, bad: usize },
}

pub struct MonitorView {
    core: Core,
    window_secs: u64,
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
        MonitorView { core, window_secs: 300, cursor: None, source: Source::Live, list: None, error: None }
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        let inks = Inks::of(ui);
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            self.toolbar(ui);
            if let Some(e) = &self.error {
                Notice::new(Tone::Bad, e.clone()).show(ui);
            }
            self.recordings_list(ui);
            ui.add_space(8.0);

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
                Text::new("Erste Messung läuft …").show(ui);
                return;
            };
            self.tiles(ui, &inks, &latest);
            ui.add_space(10.0);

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
            let mut hover = None;
            let h = 110.0;
            let mut cpu = vec![Series { name: "gesamt".into(), color: 0, values: x.cpu.clone(), fill: true }];
            if x.cpu_llm.iter().any(Option::is_some) {
                cpu.push(Series { name: "LLM-Prozesse".into(), color: 2, values: x.cpu_llm.clone(), fill: false });
            }
            hover = hover.or(Chart { title: "CPU", unit: Unit::Percent, times: &x.times, series: cpu, window, y_max: None, limit: None, height: h }
                .show(ui, &inks, self.cursor, &describe));
            ui.add_space(8.0);
            let gpu: Vec<Series> = x
                .gpu_names
                .iter()
                .enumerate()
                .map(|(i, n)| Series { name: n.clone(), color: i + 1, values: x.gpu_util[i].clone(), fill: x.gpu_names.len() == 1 })
                .collect();
            hover = hover.or(Chart { title: "GPU-Last", unit: Unit::Percent, times: &x.times, series: gpu, window, y_max: None, limit: None, height: h }
                .show(ui, &inks, self.cursor, &describe));
            ui.add_space(8.0);
            let vram_title = format!("Grafikspeicher · {}", x.primary.clone().unwrap_or_else(|| "keine GPU".into()));
            hover = hover.or(Chart {
                title: &vram_title,
                unit: Unit::Bytes,
                times: &x.times,
                series: vec![
                    Series { name: "VRAM".into(), color: 3, values: x.vram_used.clone(), fill: true },
                    Series { name: "im System-RAM".into(), color: 4, values: x.vram_shared.clone(), fill: false },
                ],
                window,
                y_max: x.vram_total,
                limit: x.vram_total.map(|t| (t, "gesamt")),
                height: h,
            }
            .show(ui, &inks, self.cursor, &describe));
            ui.add_space(8.0);
            hover = hover.or(Chart {
                title: "Arbeitsspeicher",
                unit: Unit::Bytes,
                times: &x.times,
                series: vec![Series { name: "belegt".into(), color: 5, values: x.ram_used.clone(), fill: true }],
                window,
                y_max: x.ram_total,
                limit: None,
                height: h,
            }
            .show(ui, &inks, self.cursor, &describe));
            if hover != self.cursor {
                self.cursor = hover;
                ui.ctx().request_repaint();
            }

            ui.add_space(12.0);
            let (shown, when) = match &at_cursor {
                Some(s) => (s, format!("Stand {}", describe(s.unix_ms))),
                None => (&latest, if live { "aktuell".to_string() } else { "Ende der Aufzeichnung".to_string() }),
            };
            ui.horizontal(|ui| {
                Text::new("Wer verbraucht was").role(craft::theme::TypeRole::Heading).show(ui);
                Text::new(when).shade(craft::ui::display::Shade::Muted).show(ui);
            });
            process_table(ui, &inks, shown);
            if let Some(n) = &shown.note {
                ui.add_space(6.0);
                Text::new(n.clone()).shade(craft::ui::display::Shade::Muted).show(ui);
            }
        });
    }

    fn toolbar(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            Text::new("Monitor").role(craft::theme::TypeRole::Heading).show(ui);
            ui.add_space(12.0);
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
            ui.add_space(12.0);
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
        ui.add_space(6.0);
        if list.is_empty() {
            Text::new(format!("Noch keine Aufzeichnungen in {}", recordings_dir().display())).shade(craft::ui::display::Shade::Muted).show(ui);
            return;
        }
        let mut open = None;
        for (path, size) in list {
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            // Knopf vorn, damit er auch in schmalen Fenstern sichtbar bleibt.
            ui.horizontal(|ui| {
                if button(ui, "Öffnen") {
                    open = Some(path.clone());
                }
                Text::new(format!("{name} · {}", human_bytes(*size))).show(ui);
            });
        }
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

    fn tiles(&self, ui: &mut Ui, inks: &Inks, s: &Sample) {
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
        let w = ((ui.available_width() - 5.0 * 12.0) / 5.0).clamp(120.0, 220.0);
        ui.horizontal_wrapped(|ui| {
            tile(ui, inks, w, "CPU", &pct(&s.cpu.total_percent), &format!("{} logische Kerne", s.cpu.logical_cores), false);
            tile(
                ui,
                inks,
                w,
                "Arbeitsspeicher",
                &ram_used.map(|u| human_bytes(u as u64)).unwrap_or_else(|| "—".into()),
                &format!("von {}", s.memory.total_bytes.show(|b| human_bytes(*b))),
                false,
            );
            match gpu {
                Some(g) => {
                    tile(ui, inks, w, "GPU-Last", &pct(&g.utilization_percent), &g.gpu.name, false);
                    let detail = if vram_full && spill >= 256 << 20 {
                        format!("fast voll, {} im System-RAM", human_bytes(spill))
                    } else {
                        format!("von {}", g.gpu.vram_total_bytes.show(|b| human_bytes(*b)))
                    };
                    tile(
                        ui,
                        inks,
                        w,
                        "VRAM",
                        &g.gpu.vram_used_bytes.show(|b| human_bytes(*b)),
                        &detail,
                        vram_full && spill >= 256 << 20,
                    );
                }
                None => tile(ui, inks, w, "GPU", "—", "keine erkannt", false),
            }
            tile(
                ui,
                inks,
                w,
                "LLM-Prozesse",
                &human_bytes(llm_vram),
                &format!("VRAM · {:.0} % CPU · {} Programme", llm_cpu, llm.len()),
                false,
            );
        });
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

fn process_table(ui: &mut Ui, inks: &Inks, s: &Sample) {
    if s.processes.is_empty() {
        Text::new("Keine Werte je Prozess.").shade(craft::ui::display::Shade::Muted).show(ui);
        return;
    }
    let pct = |f: &Fact<f64>| f.show(|v| format!("{v:.0} %"));
    let bytes = |f: &Fact<u64>| f.show(|b| human_bytes(*b));
    egui::Grid::new("monitor-processes").striped(true).spacing([18.0, 4.0]).show(ui, |ui| {
        for h in ["Programm", "Rolle", "CPU", "GPU", "VRAM", "im System-RAM", "RAM", "PID"] {
            ui.label(egui::RichText::new(h).strong().color(inks.text));
        }
        ui.end_row();
        for p in &s.processes {
            let name = if p.count > 1 { format!("{} ({})", p.name, p.count) } else { p.name.clone() };
            ui.label(egui::RichText::new(name).color(inks.text));
            match p.role {
                ProcessRole::Llmcraft => {
                    Badge::new("LLM Craft").variant(soft(Tone::Good)).show(ui);
                }
                ProcessRole::Inference => {
                    Badge::new("Inferenz").variant(soft(Tone::Warn)).show(ui);
                }
                ProcessRole::Other => {
                    ui.label("");
                }
            }
            for (v, f) in [
                (pct(&p.cpu_percent), &p.cpu_percent.note),
                (pct(&p.gpu_percent), &p.gpu_percent.note),
                (bytes(&p.vram_bytes), &p.vram_bytes.note),
                (bytes(&p.shared_bytes), &p.shared_bytes.note),
                (bytes(&p.ram_bytes), &p.ram_bytes.note),
            ] {
                let r = ui.label(egui::RichText::new(v).color(inks.text));
                if let Some(n) = f {
                    r.on_hover_text(n);
                }
            }
            ui.label(egui::RichText::new(p.pid.to_string()).color(inks.muted));
            ui.end_row();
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
