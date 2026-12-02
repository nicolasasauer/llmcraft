//! Entdecken: GGUF-Modelle auf Hugging Face suchen, die Dateien eines Repos
//! mit Hardware-Ampel prüfen und herunterladen. Die passende Quantisierung
//! wird als Empfehlung markiert.

use crate::app::{Core, Request, button, ghost, primary_icon, soft};
use crate::kit::{self, Pal};
use crate::library::short_tokens;
use crate::state::{Loadable, Shared};
use craft::theme::variant::Tone;
use craft::ui::buttons::Button;
use craft::ui::contract::{Bind, Entry, Props as _, Show as _, Sizing};
use craft::ui::display::{Badge, Progress, Spinner, Text};
use craft::ui::notices::Notice;
use craft::ui::pickers::Select;
use craft::ui::text::TextField;
use egui::Ui;
use llmc_commands::fit::estimate_on;
use llmc_commands::{
    Compute, FileRow, FilesArgs, HwSnapshot, Progress as CmdProgress, PullArgs, RepoFiles, SearchArgs, StarterClass, StarterEntry, Starters,
};
use llmc_core::human_bytes;
use llmc_hub::RepoHit;
use llmc_hw::{FitReport, Verdict};
use llmc_l10n::{f, t, tc};
use std::time::{Duration, Instant};

/// Wie viele Treffer eine Suche höchstens zeigt.
const SEARCH_LIMIT: u32 = 25;
/// Wie oft der Fortschritt eines Downloads ein neues Bild anfordert.
const PROGRESS_EVERY: Duration = Duration::from_millis(100);

#[derive(Clone)]
pub(crate) enum DlState {
    Running,
    Done(String),
    Failed(String),
}

#[derive(Clone)]
pub(crate) struct Download {
    pub label: String,
    pub have: u64,
    pub total: u64,
    pub state: DlState,
}

pub struct Discover {
    core: Core,
    pub(crate) query: String,
    pub(crate) results: Shared<Loadable<Vec<RepoHit>>>,
    pub(crate) files: Shared<Loadable<RepoFiles>>,
    ctx_len: u32,
    pub(crate) downloads: Shared<Vec<Download>>,
    /// Die Modelle für den Einstieg, bewertet für diesen Rechner (`hub.starters`).
    starters: Shared<Loadable<Starters>>,
}

/// Kontextlängen zur Auswahl, in Tokens.
const CONTEXTS: [u32; 6] = [2048, 4096, 8192, 16384, 32768, 65536];
/// Platz für den Knopf rechts in der Karte eines Starter-Modells.
const STARTER_ACTION_W: f32 = 130.0;
/// Abstand zwischen den Zeilen einer Liste in einer Karte.
const ROW_GAP: f32 = 2.0;
const SUGGESTIONS: [&str; 6] = ["qwen3", "gemma-3", "llama-3.2", "mistral", "phi-4", "deepseek-r1"];

impl Discover {
    pub fn new(core: Core) -> Self {
        Discover {
            core,
            query: String::new(),
            results: Shared::default(),
            files: Shared::default(),
            ctx_len: llmc_engine::DEFAULT_CONTEXT,
            downloads: Shared::default(),
            starters: Shared::default(),
        }
    }

    pub fn running_downloads(&self) -> usize {
        self.downloads.lock().iter().filter(|d| matches!(d.state, DlState::Running)).count()
    }

    /// Der erste laufende Download, für die Statusleiste.
    pub fn active_download(&self) -> Option<(String, f32)> {
        self.downloads
            .lock()
            .iter()
            .find(|d| matches!(d.state, DlState::Running))
            .map(|d| (d.label.clone(), if d.total > 0 { d.have as f32 / d.total as f32 } else { 0.0 }))
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        egui::ScrollArea::vertical().id_salt("discover").auto_shrink([false, false]).show(ui, |ui| {
            egui::Frame::new().inner_margin(egui::Margin::same(kit::PAGE_PAD)).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.page(ui);
            });
        });
    }

    fn page(&mut self, ui: &mut Ui) {
        let in_repo = !self.files.lock().is_idle();
        if in_repo {
            if ghost(ui, "chevron_left", t("Back to the results")) {
                self.files.set(Loadable::Idle);
                return;
            }
            ui.add_space(8.0);
            self.downloads_ui(ui);
            self.files_ui(ui);
            return;
        }

        kit::page_header(ui, t("Discover"), t("Find GGUF models on Hugging Face, check them and download them"), 0.0, |_| {});

        let mut go = false;
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 110.0).max(200.0);
            ui.allocate_ui(egui::vec2(w, 36.0), |ui| {
                let out = TextField::search(t("Search"), Bind::bound(&mut self.query))
                    .placeholder(t("Search a model, e.g. qwen3, gemma, mistral"))
                    .submits()
                    .sizing(Sizing::FillWidth)
                    .show(ui);
                go |= out.submitted;
            });
            go |= primary_icon(ui, "search", tc("action", "Search"), !self.query.trim().is_empty());
        });
        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            Text::new(t("Popular:")).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
            for s in SUGGESTIONS {
                if Button::new(s).variant(craft::theme::variant::Variant::SECONDARY).size(craft::theme::ControlSize::Sm).show(ui).clicks > 0 {
                    self.query = s.to_string();
                    go = true;
                }
            }
        });
        if go && !self.query.trim().is_empty() {
            self.search();
        }
        ui.add_space(kit::GAP * 1.5);

        self.downloads_ui(ui);

        let results = self.results.get();
        match results {
            Loadable::Idle => self.starters_ui(ui),
            Loadable::Loading => {
                ui.vertical_centered(|ui| {
                    ui.add_space(40.0);
                    Spinner::new().show(ui);
                });
            }
            Loadable::Failed(e) => {
                Notice::new(Tone::Bad, f("The search failed: {reason}", &[("reason", &e)])).show(ui);
            }
            Loadable::Ready(hits) => {
                kit::section_title(ui, &f("{n} hits", &[("n", &hits.len().to_string())]));
                if hits.is_empty() {
                    Text::new(t("No GGUF repos found. Another search term?")).shade(craft::ui::display::Shade::Muted).show(ui);
                }
                let mut open = None;
                kit::card(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = ROW_GAP;
                    for (i, h) in hits.iter().enumerate() {
                        if i > 0 {
                            kit::divider(ui);
                        }
                        if hit_row(ui, h) {
                            open = Some(h.id.clone());
                        }
                    }
                });
                if let Some(repo) = open {
                    self.open_repo(repo);
                }
            }
        }
    }

    fn files_ui(&mut self, ui: &mut Ui) {
        let entries: Vec<Entry<u32>> = CONTEXTS.iter().map(|&c| Entry::new(c, f("{n} tokens", &[("n", &short_tokens(c as u64))]))).collect();
        // Die Ampel rechnet mit dem Speicher, der jetzt frei ist, nicht mit dem beim Öffnen des Repos.
        let hw_now = self.core.hw.get().map(|h| HwSnapshot::from_parts(&h.gpus, &h.memory));

        let mut download: Option<(String, FileRow)> = None;
        {
            let files = self.files.lock();
            match &*files {
                Loadable::Loading => {
                    ui.vertical_centered(|ui| {
                        ui.add_space(kit::GAP * 3.0);
                        Spinner::new().show(ui);
                        Text::new(t("Reading the files and the model header…")).shade(craft::ui::display::Shade::Muted).show(ui);
                    });
                }
                Loadable::Failed(e) => {
                    Notice::new(Tone::Bad, e.clone()).show(ui);
                }
                Loadable::Idle => {}
                Loadable::Ready(rf) => {
                    let hw = hw_now.as_ref().unwrap_or(&rf.hardware);
                    let (owner, name) = rf.repo.split_once('/').unwrap_or(("", &rf.repo));
                    let mut parts = vec![f("by {owner}", &[("owner", owner)])];
                    if let Some(s) = &rf.summary {
                        if let Some(a) = s.architecture.get() {
                            parts.push(a.clone());
                        }
                        if let Some(p) = s.size_label.get() {
                            parts.push(p.clone());
                        }
                        if let Some(c) = s.context_length.get() {
                            parts.push(f("context up to {n}", &[("n", &short_tokens(*c))]));
                        }
                    }
                    kit::page_header(ui, name, &parts.join(" · "), 0.0, |_| {});
                    if rf.summary.is_none() {
                        let reason = rf.summary_error.clone().unwrap_or_default();
                        Notice::new(Tone::Warn, f("The GGUF header cannot be read, so there is no hardware check: {reason}", &[("reason", &reason)]))
                            .show(ui);
                        ui.add_space(kit::GAP);
                    }

                    // Einstellungen für den Check
                    kit::card(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.vertical(|ui| {
                                Text::new(t("Planned context length")).role(craft::theme::TypeRole::Label).show(ui);
                                Select::new(t("Context"), Bind::bound(&mut self.ctx_len), &entries).show(ui);
                            });
                            ui.add_space(kit::GAP * 2.0);
                            ui.vertical(|ui| {
                                Text::new(t("Graphics card")).role(craft::theme::TypeRole::Label).show(ui);
                                Text::new(match llmc_commands::fit::gpu_line(hw) {
                                    Some((gpu, free, _)) => f("{gpu} · {free} free", &[("gpu", &gpu), ("free", &free)]),
                                    None => t("no GPU found – models run on the CPU").to_string(),
                                })
                                .shade(craft::ui::display::Shade::Muted)
                                .show(ui);
                                Text::new(compute_hint(rf.compute, hw.gpu.is_some()))
                                    .role(craft::theme::TypeRole::Caption)
                                    .shade(craft::ui::display::Shade::Muted)
                                    .show(ui);
                            });
                        });
                    });
                    ui.add_space(kit::GAP);

                    // Bewertung jeder Variante
                    let rated: Vec<(&FileRow, Option<FitReport>)> = rf
                        .variants
                        .iter()
                        .map(|v| {
                            let rep = match (&v.auxiliary, &rf.summary) {
                                (None, Some(s)) => Some(estimate_on(rf.compute, s, v.size_bytes, self.ctx_len, rf.kv_type, hw)),
                                _ => None,
                            };
                            (v, rep)
                        })
                        .collect();
                    let recommended = recommend(&rated);

                    kit::section_title(ui, t("Files"));
                    kit::card(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = ROW_GAP;
                        for (i, (v, rep)) in rated.iter().enumerate() {
                            if i > 0 {
                                kit::divider(ui);
                            }
                            if ui.push_id(i, |ui| variant_row(ui, v, rep.as_ref(), recommended == Some(i))).inner {
                                download = Some((rf.repo.clone(), (*v).clone()));
                            }
                        }
                    });
                }
            }
        }
        if let Some((repo, v)) = download {
            self.download(repo, v);
        }
    }

    fn downloads_ui(&mut self, ui: &mut Ui) {
        let list = self.downloads.get();
        if list.is_empty() {
            return;
        }
        kit::section_title(ui, t("Downloads"));
        let mut clear = false;
        kit::card(ui, |ui| {
            for (i, d) in list.iter().enumerate().rev() {
                if i + 1 < list.len() {
                    kit::divider(ui);
                }
                ui.horizontal(|ui| {
                    let w = ui.available_width() - 120.0;
                    ui.allocate_ui_with_layout(egui::vec2(w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                        ui.set_width(w);
                        Text::new(kit::ellipsize_middle(&d.label, 64)).role(craft::theme::TypeRole::BodyStrong).show(ui);
                        match &d.state {
                            DlState::Running => {
                                let frac = if d.total > 0 { d.have as f32 / d.total as f32 } else { 0.0 };
                                Text::new(f(
                                    "{have} of {total} · {percent} %",
                                    &[("have", &human_bytes(d.have)), ("total", &human_bytes(d.total)), ("percent", &format!("{:.0}", frac * 100.0))],
                                ))
                                .role(craft::theme::TypeRole::Caption)
                                .shade(craft::ui::display::Shade::Muted)
                                .show(ui);
                                ui.add_space(4.0);
                                Progress::new(frac).show(ui);
                            }
                            DlState::Done(_) => {
                                Text::new(f("done · {size}", &[("size", &human_bytes(d.total))]))
                                    .role(craft::theme::TypeRole::Caption)
                                    .tone(Tone::Good)
                                    .show(ui);
                            }
                            DlState::Failed(e) => {
                                Text::new(e.clone()).role(craft::theme::TypeRole::Caption).tone(Tone::Bad).show(ui);
                            }
                        }
                    });
                    if let DlState::Done(model) = &d.state
                        && ui.push_id(i, |ui| primary_icon(ui, "note", tc("action", "Chat"), true)).inner
                    {
                        self.core.ask(Request::Chat(model.clone()));
                    }
                });
            }
            if list.iter().any(|d| !matches!(d.state, DlState::Running)) {
                ui.add_space(6.0);
                if button(ui, t("Hide finished ones")) {
                    clear = true;
                }
            }
        });
        if clear {
            self.downloads.lock().retain(|d| matches!(d.state, DlState::Running));
        }
        ui.add_space(kit::GAP);
    }

    /// `hub.search`
    pub(crate) fn search(&mut self) {
        let query = self.query.trim().to_string();
        self.files.set(Loadable::Idle);
        self.core.load(&self.results, move |cmd| async move { llmc_commands::search(&cmd, SearchArgs { query, limit: SEARCH_LIMIT }).await });
    }

    /// `hub.files`
    fn open_repo(&mut self, repo: String) {
        let context_length = Some(self.ctx_len);
        self.core.load(&self.files, move |cmd| async move { llmc_commands::files(&cmd, FilesArgs { repo, context_length, kv: None }).await });
    }

    /// Die Modelle für den Einstieg: eine Karte je Modell, eines davon empfohlen.
    fn starters_ui(&mut self, ui: &mut Ui) {
        if self.starters.lock().is_idle() && !self.core.demo {
            self.core.load(&self.starters, |cmd| async move { llmc_commands::starters(&cmd, Default::default()).await });
        }
        let starters = self.starters.get();
        let Loadable::Ready(s) = starters else {
            if let Loadable::Failed(e) = starters {
                Notice::new(Tone::Warn, e).show(ui);
            }
            kit::empty_state(
                ui,
                "search",
                t("What would you like to try?"),
                t("Search for a model. LLM Craft shows for every file whether it fits this computer."),
                |_| {},
            );
            return;
        };
        kit::section_title(ui, t("Good models to start with"));
        Text::new(compute_hint(s.compute, s.hardware.gpu.is_some())).shade(craft::ui::display::Shade::Muted).show(ui);
        ui.add_space(kit::GAP);
        let mut pull: Option<StarterEntry> = None;
        for (i, e) in s.models.iter().enumerate() {
            kit::card(ui, |ui| {
                ui.horizontal(|ui| {
                    let w = (ui.available_width() - STARTER_ACTION_W).max(STARTER_ACTION_W);
                    ui.allocate_ui_with_layout(egui::vec2(w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                        ui.set_width(w);
                        ui.horizontal_wrapped(|ui| {
                            Text::new(e.starter.name).role(craft::theme::TypeRole::BodyStrong).show(ui);
                            Badge::new(t(e.verdict.label())).variant(soft(verdict_tone(e.verdict))).show(ui);
                            if e.recommended {
                                Badge::new(t("Recommended"))
                                    .variant(craft::theme::variant::Variant::look(craft::theme::variant::Emphasis::Solid, Tone::Accent))
                                    .tooltip(t("The best of these that runs well on this computer"))
                                    .show(ui);
                            }
                        });
                        Text::new(class_text(e.starter.class)).shade(craft::ui::display::Shade::Muted).show(ui);
                        let facts = f(
                            "about {size} to download · {licence}",
                            &[("size", &human_bytes(e.starter.approx_bytes)), ("licence", e.starter.license)],
                        );
                        Text::new(facts).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Faint).show(ui);
                    });
                    ui.push_id(("starter", i), |ui| {
                        let b = Button::new(t("Download")).icon(kit::icon("arrow_down"));
                        let b = if e.recommended { b.variant(craft::theme::variant::Variant::PRIMARY) } else { b };
                        if b.show(ui).clicks > 0 {
                            pull = Some(e.clone());
                        }
                    });
                });
            });
            ui.add_space(kit::GAP / 2.0);
        }
        if let Some(e) = pull {
            let args = PullArgs { repo: e.starter.repo.to_string(), quant: Some(e.starter.quant.to_string()), file: None, force: true };
            self.pull(e.starter.name.to_string(), e.starter.approx_bytes, args);
        }
    }

    /// Lädt die Datei einer Variante.
    fn download(&mut self, repo: String, v: FileRow) {
        let Some(file) = v.files.first().cloned() else { return };
        let label = file.rsplit('/').next().unwrap_or(&file).to_string();
        self.pull(label, v.size_bytes, PullArgs { repo, quant: None, file: Some(file), force: true });
    }

    /// `hub.pull`, mit Fortschritt. `total` ist die erwartete Größe, bis der Download die genaue meldet.
    fn pull(&mut self, label: String, total: u64, args: PullArgs) {
        let index = {
            let mut list = self.downloads.lock();
            list.push(Download { label, have: 0, total, state: DlState::Running });
            list.len() - 1
        };
        let (downloads, ctx, core) = (self.downloads.clone(), self.core.ctx.clone(), self.core.clone());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let cmd = self.core.cmd.clone().with_progress(tx);
        let update = move |downloads: &Shared<Vec<Download>>, change: &dyn Fn(&mut Download)| {
            if let Some(d) = downloads.lock().get_mut(index) {
                change(d);
            }
        };
        let (progress_list, progress_ctx) = (downloads.clone(), ctx.clone());
        self.core.rt.spawn(async move {
            let mut last = Instant::now();
            while let Some(p) = rx.recv().await {
                if let CmdProgress::Bytes { done, total, .. } = p {
                    update(&progress_list, &|d| {
                        d.have = done;
                        if let Some(&exact) = total.get() {
                            d.total = exact;
                        }
                    });
                    if last.elapsed() >= PROGRESS_EVERY {
                        last = Instant::now();
                        progress_ctx.request_repaint();
                    }
                }
            }
        });
        self.core.rt.spawn(async move {
            // Die Ampel hat der Nutzer in der Liste gesehen; der Klick auf „Laden“ ist die Entscheidung.
            let result = llmc_commands::pull(&cmd, args).await;
            drop(cmd);
            match result {
                Ok(r) => {
                    update(&downloads, &|d| {
                        d.have = d.total;
                        d.state = DlState::Done(r.model.clone());
                    });
                    core.refresh_models();
                }
                Err(e) => update(&downloads, &|d| d.state = DlState::Failed(e.message.clone())),
            }
            ctx.request_repaint();
        });
    }
}

/// Eine Zeile der Suchergebnisse. Liefert `true` beim Klick.
fn hit_row(ui: &mut Ui, h: &RepoHit) -> bool {
    let (owner, name) = h.id.split_once('/').unwrap_or(("", &h.id));
    let gated = !matches!(h.gated, serde_json::Value::Bool(false) | serde_json::Value::Null);
    kit::clickable_frame(ui, false, |ui| {
        ui.horizontal(|ui| {
            let w = ui.available_width() - 230.0;
            ui.allocate_ui_with_layout(egui::vec2(w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                ui.set_width(w);
                Text::new(name.to_string()).role(craft::theme::TypeRole::BodyStrong).show(ui);
                Text::new(owner.to_string()).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                kit::show_icon(ui, "chevron_right");
                ui.add_space(8.0);
                Text::new(kit::human_count(h.likes)).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
                kit::show_icon(ui, "star");
                ui.add_space(6.0);
                Text::new(kit::human_count(h.downloads)).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
                kit::show_icon(ui, "arrow_down");
                if gated {
                    ui.add_space(6.0);
                    Badge::new(t("gated"))
                        .variant(soft(Tone::Warn))
                        .tooltip(t("Request access on huggingface.co and store a token under System."))
                        .show(ui);
                }
            });
        });
    })
    .clicked()
}

/// Eine Datei-Variante mit Ampel. Liefert `true`, wenn geladen werden soll.
fn variant_row(ui: &mut Ui, v: &FileRow, rep: Option<&FitReport>, recommended: bool) -> bool {
    let pal = Pal::of(ui);
    let mut go = false;
    egui::Frame::new()
        .fill(if recommended { pal.accent_soft } else { egui::Color32::TRANSPARENT })
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.allocate_ui_with_layout(egui::vec2(120.0, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                    ui.set_width(120.0);
                    Text::new(v.quant.clone().unwrap_or_else(|| "?".into())).role(craft::theme::TypeRole::BodyStrong).show(ui);
                    if v.files.len() > 1 {
                        Text::new(f("{n} parts", &[("n", &v.files.len().to_string())]))
                            .role(craft::theme::TypeRole::Caption)
                            .shade(craft::ui::display::Shade::Muted)
                            .show(ui);
                    }
                });
                ui.allocate_ui_with_layout(egui::vec2(90.0, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                    ui.set_width(90.0);
                    Text::new(human_bytes(v.size_bytes)).show(ui);
                });
                match (&v.auxiliary, rep) {
                    (Some(kind), _) => {
                        Text::new(f("Auxiliary file: {kind}", &[("kind", kind)])).shade(craft::ui::display::Shade::Muted).show(ui);
                    }
                    (None, Some(rep)) => {
                        let tip = format!(
                            "{} · {}",
                            f("Needs {size}", &[("size", &rep.total_bytes.explain(|b| human_bytes(*b)))]),
                            rep.reason.clone().unwrap_or_default()
                        );
                        Badge::new(t(rep.verdict.label())).variant(soft(verdict_tone(rep.verdict))).tooltip(tip).show(ui);
                        if recommended {
                            Badge::new(t("Recommended"))
                                .variant(craft::theme::variant::Variant::look(craft::theme::variant::Emphasis::Solid, Tone::Accent))
                                .tooltip(t("The largest quantization that fits your graphics memory"))
                                .show(ui);
                        }
                    }
                    (None, None) => {
                        Text::new("—").shade(craft::ui::display::Shade::Muted).show(ui);
                    }
                }
                if v.auxiliary.is_none() {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let b = Button::new(t("Download")).icon(kit::icon("arrow_down"));
                        let b = if recommended { b.variant(craft::theme::variant::Variant::PRIMARY) } else { b };
                        go = b.show(ui).clicks > 0;
                    });
                }
            });
        });
    go
}

/// Die größte Variante, die passt; sonst die kleinste, die knapp passt.
fn recommend(rated: &[(&FileRow, Option<FitReport>)]) -> Option<usize> {
    let pick = |want: Verdict, largest: bool| {
        let it = rated.iter().enumerate().filter(|(_, (_, r))| r.as_ref().is_some_and(|r| r.verdict == want));
        if largest { it.max_by_key(|(_, (v, _))| v.size_bytes).map(|(i, _)| i) } else { it.min_by_key(|(_, (v, _))| v.size_bytes).map(|(i, _)| i) }
    };
    pick(Verdict::Fits, true).or_else(|| pick(Verdict::Tight, false))
}

fn verdict_tone(v: Verdict) -> Tone {
    match v {
        Verdict::Fits => Tone::Good,
        Verdict::Tight | Verdict::PartialCpu => Tone::Warn,
        Verdict::TooLarge => Tone::Bad,
        Verdict::NotEstimable => Tone::Neutral,
    }
}

/// Wofür ein Starter-Modell gut ist, in einem Satz.
fn class_text(c: StarterClass) -> &'static str {
    match c {
        StarterClass::Fast => t("Small and quick, also on a laptop without a graphics card. Good for short questions and simple texts."),
        StarterClass::Balanced => t("A good middle: clearly better answers and it can think step by step, still modest in memory."),
        StarterClass::Strong => t("Better answers and reasoning, for a graphics card with 8 GB or more."),
        StarterClass::Strongest => t("The best answers of this list, for a graphics card with 12 GB or more."),
    }
}

/// Wogegen die Ampel rechnet, und warum.
fn compute_hint(compute: Compute, has_gpu: bool) -> &'static str {
    match (compute, has_gpu) {
        (Compute::Gpu, _) => t("Checked against your graphics memory: llama-server runs downloaded models on the graphics card."),
        (Compute::Cpu, true) => t(
            "Checked against your main memory: the built-in engine computes on the CPU. Install llama-server (see System) to use the graphics card.",
        ),
        (Compute::Cpu, false) => t("Checked against your main memory: no graphics card was found, so models compute on the CPU."),
    }
}
