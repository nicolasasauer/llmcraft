//! Bibliothek: vorhandene Modelle aller Backends, Suche auf Hugging Face,
//! Dateien eines Repos mit Hardware-Ampel und Downloads mit Fortschritt.

use crate::app::{Core, button, gap, primary, row, soft};
use crate::state::{Loadable, Shared};
use craft::theme::TypeRole;
use craft::theme::variant::Tone;
use craft::ui::contract::{Bind, Entry, Gap, Props as _, Show as _, Sizing};
use craft::ui::display::{Badge, Progress, Shade, Spinner, Text};
use craft::ui::notices::Notice;
use craft::ui::pickers::Select;
use craft::ui::text::TextField;
use egui::Ui;
use llmc_commands::fit::estimate;
use llmc_commands::{FileRow, FilesArgs, HwSnapshot, Progress as CmdProgress, PullArgs, RepoFiles, SearchArgs};
use llmc_core::human_bytes;
use llmc_hub::RepoHit;
use llmc_hw::Verdict;
use llmc_l10n::{f, t, tc};
use std::time::{Duration, Instant};

/// Wie viele Treffer eine Suche höchstens zeigt.
const SEARCH_LIMIT: u32 = 25;
/// Wie oft der Fortschritt eines Downloads ein neues Bild anfordert.
const PROGRESS_EVERY: Duration = Duration::from_millis(100);
/// Kontextlängen zur Auswahl, in Tokens.
const CONTEXTS: [u32; 6] = [2048, 4096, 8192, 16384, 32768, 65536];

#[derive(Clone)]
enum DlState {
    Running,
    Done(String),
    Failed(String),
}

#[derive(Clone)]
struct Download {
    label: String,
    have: u64,
    total: u64,
    state: DlState,
}

pub struct Library {
    core: Core,
    filter: String,
    query: String,
    results: Shared<Loadable<Vec<RepoHit>>>,
    files: Shared<Loadable<RepoFiles>>,
    ctx_len: u32,
    downloads: Shared<Vec<Download>>,
    open_in_chat: Option<String>,
}

impl Library {
    pub fn new(core: Core) -> Self {
        Library {
            core,
            filter: String::new(),
            query: String::new(),
            results: Shared::default(),
            files: Shared::default(),
            ctx_len: llmc_engine::DEFAULT_CONTEXT,
            downloads: Shared::default(),
            open_in_chat: None,
        }
    }

    pub fn take_open_in_chat(&mut self) -> Option<String> {
        self.open_in_chat.take()
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        ui.columns(2, |cols| {
            if let [local, hub] = cols {
                egui::ScrollArea::vertical().id_salt("local").auto_shrink([false, false]).show(local, |ui| self.local(ui));
                egui::ScrollArea::vertical().id_salt("hub").auto_shrink([false, false]).show(hub, |ui| self.hub(ui));
            }
        });
    }

    fn local(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            Text::new(t("My models")).role(TypeRole::Heading).show(ui);
            if button(ui, t("Refresh")) {
                self.core.refresh_models();
            }
        });
        TextField::new(t("Filter"), Bind::bound(&mut self.filter)).placeholder(t("Filter models")).sizing(Sizing::FillWidth).show(ui);
        gap(ui, Gap::Stack);

        let models = self.core.models.get();
        match models {
            Loadable::Idle | Loadable::Loading => {
                Spinner::new().show(ui);
            }
            Loadable::Failed(e) => {
                Notice::new(Tone::Bad, e).show(ui);
            }
            Loadable::Ready(list) => {
                for (backend, err) in &list.errors {
                    Notice::new(Tone::Warn, f("{backend} cannot be reached: {reason}", &[("backend", backend), ("reason", err)])).show(ui);
                }
                let needle = self.filter.to_lowercase();
                let mut last_backend = "";
                let mut shown = 0;
                for m in list.models.iter().filter(|m| needle.is_empty() || m.full_name().to_lowercase().contains(&needle)) {
                    shown += 1;
                    if m.backend != last_backend {
                        gap(ui, Gap::Section);
                        Text::new(backend_title(m.backend)).role(TypeRole::SectionCaption).show(ui);
                        last_backend = m.backend;
                    }
                    row(
                        ui,
                        2.0,
                        |ui| {
                            Text::new(m.id.clone()).role(TypeRole::BodyStrong).show(ui);
                            let line = f(
                                "{size} · {quant} · {disk} · context {context}",
                                &[
                                    ("size", &m.parameter_size.show(|s| s.clone())),
                                    ("quant", &m.quantization.show(|s| s.clone())),
                                    ("disk", &m.disk_bytes.show(|b| human_bytes(*b))),
                                    ("context", &m.context_length.show(|c| c.to_string())),
                                ],
                            );
                            Text::new(line).shade(Shade::Muted).show(ui);
                        },
                        |ui| {
                            if m.state == llmc_engine::ModelState::Loaded {
                                Badge::new(t("loaded")).variant(soft(Tone::Good)).show(ui);
                            }
                            if button(ui, tc("action", "Chat")) {
                                self.open_in_chat = Some(m.full_name());
                            }
                        },
                    );
                    ui.separator();
                }
                if shown == 0 {
                    let empty = if list.models.is_empty() {
                        t("No models yet. Search Hugging Face on the right and download one.")
                    } else {
                        t("No model matches the filter.")
                    };
                    Text::new(empty).shade(Shade::Muted).show(ui);
                }
            }
        }
    }

    fn hub(&mut self, ui: &mut Ui) {
        Text::new("Hugging Face").role(TypeRole::Heading).show(ui);
        let has_query = !self.query.trim().is_empty();
        let (submitted, clicked) = row(
            ui,
            1.0,
            |ui| {
                TextField::new(t("Search"), Bind::bound(&mut self.query))
                    .placeholder(t("e.g. qwen3, gemma, mistral"))
                    .sizing(Sizing::FillWidth)
                    .show(ui)
                    .submitted
            },
            |ui| primary(ui, tc("action", "Search"), has_query),
        );
        if (submitted || clicked) && has_query {
            self.search();
        }

        self.downloads_ui(ui);

        // Gewähltes Repo mit seinen Dateien.
        if !self.files.lock().is_idle() {
            gap(ui, Gap::Section);
            if button(ui, t("← Back to the search results")) {
                self.files.set(Loadable::Idle);
                return;
            }
            self.files_ui(ui);
            return;
        }

        gap(ui, Gap::Section);
        let results = self.results.get();
        match results {
            Loadable::Idle => {
                Text::new(t("Search GGUF models, check their files and download them.")).shade(Shade::Muted).show(ui);
            }
            Loadable::Loading => {
                Spinner::new().show(ui);
            }
            Loadable::Failed(e) => {
                Notice::new(Tone::Bad, e).show(ui);
            }
            Loadable::Ready(hits) => {
                if hits.is_empty() {
                    Text::new(t("No hits.")).show(ui);
                }
                for h in hits {
                    row(
                        ui,
                        2.0,
                        |ui| {
                            Text::new(h.id.clone()).role(TypeRole::BodyStrong).show(ui);
                            let line = f("{downloads} downloads · {likes} likes", &[("downloads", &h.downloads.to_string()), ("likes", &h.likes.to_string())]);
                            Text::new(line).shade(Shade::Muted).show(ui);
                        },
                        |ui| {
                            if !matches!(h.gated, serde_json::Value::Bool(false) | serde_json::Value::Null) {
                                Badge::new(t("gated"))
                                    .variant(soft(Tone::Warn))
                                    .tooltip(t("Request access on huggingface.co and store a token under System."))
                                    .show(ui);
                            }
                            if button(ui, t("Files")) {
                                self.open_repo(h.id.clone());
                            }
                        },
                    );
                    ui.separator();
                }
            }
        }
    }

    fn files_ui(&mut self, ui: &mut Ui) {
        let entries: Vec<Entry<u32>> = CONTEXTS.iter().map(|&c| Entry::new(c, f("{n} tokens", &[("n", &c.to_string())]))).collect();
        // Die Ampel rechnet mit dem Speicher, der jetzt frei ist, nicht mit dem beim Öffnen des Repos.
        let hw = self.core.hw.get().map(|h| HwSnapshot::from_parts(&h.gpus, &h.memory));

        let mut download: Option<FileRow> = None;
        {
            let files = self.files.lock();
            match &*files {
                Loadable::Loading => {
                    Spinner::new().show(ui);
                }
                Loadable::Failed(e) => {
                    Notice::new(Tone::Bad, e.clone()).show(ui);
                }
                Loadable::Idle => {}
                Loadable::Ready(rf) => {
                    let hw = hw.as_ref().unwrap_or(&rf.hardware);
                    Text::new(rf.repo.clone()).role(TypeRole::Title).show(ui);
                    match (&rf.summary, &rf.summary_error) {
                        (Some(s), _) => {
                            let line = f(
                                "{name} · {architecture} · context up to {context}",
                                &[
                                    ("name", &s.name.show(|n| n.clone())),
                                    ("architecture", &s.architecture.show(|a| a.clone())),
                                    ("context", &s.context_length.show(|c| c.to_string())),
                                ],
                            );
                            Text::new(line).shade(Shade::Muted).show(ui);
                        }
                        (None, e) => {
                            let reason = e.clone().unwrap_or_default();
                            Notice::new(Tone::Warn, f("The GGUF header cannot be read, so there is no hardware check: {reason}", &[("reason", &reason)])).show(ui);
                        }
                    }
                    ui.horizontal(|ui| {
                        Select::new(t("Context"), Bind::bound(&mut self.ctx_len), &entries).show(ui);
                        let line = match llmc_commands::fit::gpu_line(hw) {
                            Some((gpu, free, _)) => f("{gpu}: {free} free", &[("gpu", &gpu), ("free", &free)]),
                            None => t("no GPU found").to_string(),
                        };
                        Text::new(line).shade(Shade::Muted).show(ui);
                    });
                    gap(ui, Gap::Stack);
                    let spacing = [Gap::Section.points(ui), Gap::Stack.points(ui)];
                    egui::Grid::new("variants").striped(true).num_columns(4).spacing(spacing).show(ui, |ui| {
                        for v in &rf.variants {
                            Text::new(v.quant.clone().unwrap_or_else(|| "?".into())).role(TypeRole::BodyStrong).show(ui);
                            Text::new(human_bytes(v.size_bytes)).show(ui);
                            match (&v.auxiliary, &rf.summary) {
                                (Some(kind), _) => {
                                    Text::new(kind.clone()).shade(Shade::Muted).show(ui);
                                }
                                (None, Some(s)) => {
                                    let rep = estimate(s, v.size_bytes, self.ctx_len, rf.kv_type, hw);
                                    let tip = format!(
                                        "{} · {}",
                                        f("Total {size}", &[("size", &rep.total_bytes.explain(|b| human_bytes(*b)))]),
                                        rep.reason.clone().unwrap_or_default()
                                    );
                                    Badge::new(t(rep.verdict.label())).variant(soft(verdict_tone(rep.verdict))).tooltip(tip).show(ui);
                                }
                                (None, None) => {
                                    Text::new("—").show(ui);
                                }
                            }
                            if v.auxiliary.is_none() {
                                if button(ui, t("Download")) {
                                    download = Some(v.clone());
                                }
                            } else {
                                Text::new("").show(ui);
                            }
                            ui.end_row();
                        }
                    });
                }
            }
        }
        if let Some(v) = download {
            let repo = self.files.lock().ready().map(|rf| rf.repo.clone());
            if let Some(repo) = repo {
                self.download(repo, v);
            }
        }
    }

    fn downloads_ui(&mut self, ui: &mut Ui) {
        let list = self.downloads.get();
        if list.is_empty() {
            return;
        }
        gap(ui, Gap::Section);
        Text::new(t("Downloads")).role(TypeRole::SectionCaption).show(ui);
        for d in list.iter().rev() {
            match &d.state {
                DlState::Running => {
                    let line = f("{file} – {have} of {total}", &[("file", &d.label), ("have", &human_bytes(d.have)), ("total", &human_bytes(d.total))]);
                    Text::new(line).show(ui);
                    Progress::new(if d.total > 0 { d.have as f32 / d.total as f32 } else { 0.0 }).show(ui);
                }
                DlState::Done(model) => {
                    ui.horizontal(|ui| {
                        Badge::new(t("done")).variant(soft(Tone::Good)).show(ui);
                        Text::new(d.label.clone()).show(ui);
                        if button(ui, tc("action", "Chat")) {
                            self.open_in_chat = Some(model.clone());
                        }
                    });
                }
                DlState::Failed(e) => {
                    Notice::new(Tone::Bad, format!("{}: {e}", d.label)).show(ui);
                }
            }
        }
    }

    /// `hub.search`
    fn search(&mut self) {
        let query = self.query.trim().to_string();
        self.files.set(Loadable::Idle);
        self.core.load(&self.results, move |cmd| async move { llmc_commands::search(&cmd, SearchArgs { query, limit: SEARCH_LIMIT }).await });
    }

    /// `hub.files`
    fn open_repo(&mut self, repo: String) {
        let context_length = Some(self.ctx_len);
        self.core.load(&self.files, move |cmd| async move { llmc_commands::files(&cmd, FilesArgs { repo, context_length, kv: None }).await });
    }

    /// `hub.pull`, mit Fortschritt.
    fn download(&mut self, repo: String, v: FileRow) {
        let Some(file) = v.files.first().cloned() else { return };
        let label = file.rsplit('/').next().unwrap_or(&file).to_string();
        let index = {
            let mut list = self.downloads.lock();
            list.push(Download { label, have: 0, total: v.size_bytes, state: DlState::Running });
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
                if let CmdProgress::Bytes { done, .. } = p {
                    update(&progress_list, &|d| d.have = done);
                    if last.elapsed() >= PROGRESS_EVERY {
                        last = Instant::now();
                        progress_ctx.request_repaint();
                    }
                }
            }
        });
        self.core.rt.spawn(async move {
            // Die Ampel hat der Nutzer in der Liste gesehen; der Klick auf „Laden“ ist die Entscheidung.
            let result = llmc_commands::pull(&cmd, PullArgs { repo, quant: None, file: Some(file), force: true }).await;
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

fn verdict_tone(v: Verdict) -> Tone {
    match v {
        Verdict::Fits => Tone::Good,
        Verdict::Tight | Verdict::PartialCpu => Tone::Warn,
        Verdict::TooLarge => Tone::Bad,
        Verdict::NotEstimable => Tone::Neutral,
    }
}

fn backend_title(b: &str) -> &'static str {
    match b {
        "llmcraft" => t("Your own GGUF files (built-in engine)"),
        "llamacpp" => t("Through llama-server (optional)"),
        "ollama" => "Ollama",
        "lmstudio" => "LM Studio",
        _ => t("Others"),
    }
}
