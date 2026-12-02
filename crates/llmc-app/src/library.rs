//! Bibliothek: vorhandene Modelle aller Backends, Suche auf Hugging Face,
//! Dateien eines Repos mit Hardware-Ampel und Downloads mit Fortschritt.

use crate::app::{button, primary, row, Core};
use crate::state::{Loadable, Shared};
use craft::theme::variant::Tone;
use craft::ui::contract::{Bind, Entry, Props as _, Show as _, Sizing};
use craft::ui::display::{Badge, Progress, Spinner, Text};
use craft::ui::notices::Notice;
use craft::ui::pickers::Select;
use craft::ui::text::TextField;
use egui::Ui;
use llmc_core::{human_bytes, Fact};
use llmc_gguf::{KvType, ModelSummary};
use llmc_hub::{RepoHit, Variant};
use llmc_hw::{FitInput, Verdict};

struct RepoFiles {
    repo: String,
    summary: Result<ModelSummary, String>,
    variants: Vec<Variant>,
}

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

const CONTEXTS: [u32; 6] = [2048, 4096, 8192, 16384, 32768, 65536];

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
            egui::ScrollArea::vertical().id_salt("local").auto_shrink([false, false]).show(&mut cols[0], |ui| self.local(ui));
            egui::ScrollArea::vertical().id_salt("hub").auto_shrink([false, false]).show(&mut cols[1], |ui| self.hub(ui));
        });
    }

    fn local(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            Text::new("Meine Modelle").role(craft::theme::TypeRole::Heading).show(ui);
            if button(ui, "Aktualisieren") {
                self.core.refresh_models();
            }
        });
        TextField::new("Filter", Bind::bound(&mut self.filter)).placeholder("Modelle filtern").sizing(Sizing::FillWidth).show(ui);
        ui.add_space(6.0);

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
                    Notice::new(Tone::Warn, format!("{backend} nicht erreichbar: {err}")).show(ui);
                }
                let needle = self.filter.to_lowercase();
                let mut last_backend = "";
                for m in list.models.iter().filter(|m| needle.is_empty() || m.full_name().to_lowercase().contains(&needle)) {
                    if m.backend != last_backend {
                        ui.add_space(8.0);
                        Text::new(backend_title(m.backend)).role(craft::theme::TypeRole::SectionCaption).show(ui);
                        last_backend = m.backend;
                    }
                    row(ui, 170.0, |ui| {
                            Text::new(m.id.clone()).role(craft::theme::TypeRole::BodyStrong).show(ui);
                            let line = format!(
                                "{} · {} · {} · Kontext {}",
                                m.parameter_size.show(|s| s.clone()),
                                m.quantization.show(|s| s.clone()),
                                m.disk_bytes.show(|b| human_bytes(*b)),
                                m.context_length.show(|c| c.to_string())
                            );
                            Text::new(line).shade(craft::ui::display::Shade::Muted).show(ui);
                        }, |ui| {
                            if m.state == llmc_engine::ModelState::Loaded {
                                Badge::new("geladen").variant(crate::app::soft(Tone::Good)).show(ui);
                            }
                            if button(ui, "Chatten") {
                                self.open_in_chat = Some(m.full_name());
                            }
                        });
                    ui.separator();
                }
            }
        }
    }

    fn hub(&mut self, ui: &mut Ui) {
        Text::new("Hugging Face").role(craft::theme::TypeRole::Heading).show(ui);
        let mut go = false;
        ui.horizontal(|ui| {
            let out = TextField::new("Suche", Bind::bound(&mut self.query))
                .placeholder("z. B. qwen3, gemma, mistral")
                .sizing(Sizing::FillWidth)
                .show(ui);
            go |= out.submitted;
            go |= primary(ui, "Suchen", !self.query.trim().is_empty());
        });
        if go && !self.query.trim().is_empty() {
            self.search();
        }

        self.downloads_ui(ui);

        // Gewähltes Repo mit seinen Dateien.
        let mut back = false;
        if let Loadable::Ready(_) | Loadable::Loading | Loadable::Failed(_) = &*self.files.lock() {
            back = true;
        }
        if back {
            ui.add_space(8.0);
            if button(ui, "← Zurück zu den Suchergebnissen") {
                self.files.set(Loadable::Idle);
                return;
            }
            self.files_ui(ui);
            return;
        }

        ui.add_space(8.0);
        let results = self.results.get();
        match results {
            Loadable::Idle => {
                Text::new("GGUF-Modelle suchen, Dateien prüfen und herunterladen.").shade(craft::ui::display::Shade::Muted).show(ui);
            }
            Loadable::Loading => {
                Spinner::new().show(ui);
            }
            Loadable::Failed(e) => {
                Notice::new(Tone::Bad, e).show(ui);
            }
            Loadable::Ready(hits) => {
                if hits.is_empty() {
                    Text::new("Keine Treffer.").show(ui);
                }
                for h in hits {
                    row(ui, 180.0, |ui| {
                            Text::new(h.id.clone()).role(craft::theme::TypeRole::BodyStrong).show(ui);
                            Text::new(format!("{} Downloads · {} Likes", h.downloads, h.likes)).shade(craft::ui::display::Shade::Muted).show(ui);
                        }, |ui| {
                            if !matches!(h.gated, serde_json::Value::Bool(false) | serde_json::Value::Null) {
                                Badge::new("geschützt").variant(crate::app::soft(Tone::Warn)).tooltip("Zugang auf huggingface.co freischalten und HF_TOKEN setzen").show(ui);
                            }
                            if button(ui, "Dateien") {
                                self.open_repo(h.id.clone());
                            }
                        });
                    ui.separator();
                }
            }
        }
    }

    fn files_ui(&mut self, ui: &mut Ui) {
        let entries: Vec<Entry<u32>> = CONTEXTS.iter().map(|&c| Entry::new(c, format!("{c} Tokens"))).collect();
        let hw = self.core.hw.get();
        let gpu = hw.as_ref().and_then(|h| h.gpus.primary().cloned());
        let vram_free = gpu.as_ref().map(|g| g.vram_free_bytes()).unwrap_or_else(|| Fact::unknown("keine GPU erkannt"));
        let ram = hw.as_ref().map(|h| h.memory.available_bytes.clone()).unwrap_or_else(|| Fact::unknown("noch nicht gelesen"));

        let mut download: Option<Variant> = None;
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
                    Text::new(rf.repo.clone()).role(craft::theme::TypeRole::Title).show(ui);
                    match &rf.summary {
                        Ok(s) => {
                            Text::new(format!(
                                "{} · {} · Kontext bis {}",
                                s.name.show(|n| n.clone()),
                                s.architecture.show(|a| a.clone()),
                                s.context_length.show(|c| c.to_string())
                            ))
                            .shade(craft::ui::display::Shade::Muted)
                            .show(ui);
                        }
                        Err(e) => {
                            Notice::new(Tone::Warn, format!("GGUF-Kopf nicht lesbar, kein Hardware-Check: {e}")).show(ui);
                        }
                    }
                    ui.horizontal(|ui| {
                        Select::new("Kontext", Bind::bound(&mut self.ctx_len), &entries).show(ui);
                        Text::new(match &gpu {
                            Some(g) => format!("{}: {} frei", g.name, vram_free.explain(|b| human_bytes(*b))),
                            None => "keine GPU erkannt".into(),
                        })
                        .shade(craft::ui::display::Shade::Muted)
                        .show(ui);
                    });
                    ui.add_space(6.0);
                    egui::Grid::new("variants").striped(true).num_columns(4).spacing([16.0, 6.0]).show(ui, |ui| {
                        for v in &rf.variants {
                            Text::new(v.quant.clone().unwrap_or_else(|| "?".into())).role(craft::theme::TypeRole::BodyStrong).show(ui);
                            Text::new(human_bytes(v.total_size())).show(ui);
                            match (&v.auxiliary, &rf.summary) {
                                (Some(kind), _) => {
                                    Text::new(kind.clone()).shade(craft::ui::display::Shade::Muted).show(ui);
                                }
                                (None, Ok(s)) => {
                                    let rep = llmc_hw::estimate(&FitInput {
                                        weights_bytes: v.total_size(),
                                        kv_bytes_per_token: s.kv_bytes_per_token(KvType::F16),
                                        context_length: self.ctx_len as u64,
                                        vram_free_bytes: vram_free.clone(),
                                        ram_available_bytes: ram.clone(),
                                    });
                                    let tip = format!(
                                        "Gesamt {} · {}",
                                        rep.total_bytes.explain(|b| human_bytes(*b)),
                                        rep.reason.clone().unwrap_or_default()
                                    );
                                    Badge::new(rep.verdict.label()).variant(crate::app::soft(verdict_tone(rep.verdict))).tooltip(tip).show(ui);
                                }
                                (None, Err(_)) => {
                                    Text::new("—").show(ui);
                                }
                            }
                            if v.auxiliary.is_none() && button(ui, "Laden") {
                                download = Some(v.clone());
                            } else if v.auxiliary.is_some() {
                                ui.label("");
                            }
                            ui.end_row();
                        }
                    });
                }
            }
        }
        if let Some(v) = download {
            self.download(v);
        }
    }

    fn downloads_ui(&mut self, ui: &mut Ui) {
        let list = self.downloads.get();
        if list.is_empty() {
            return;
        }
        ui.add_space(8.0);
        Text::new("Downloads").role(craft::theme::TypeRole::SectionCaption).show(ui);
        for d in list.iter().rev() {
            match &d.state {
                DlState::Running => {
                    Text::new(format!("{} – {} von {}", d.label, human_bytes(d.have), human_bytes(d.total))).show(ui);
                    Progress::new(if d.total > 0 { d.have as f32 / d.total as f32 } else { 0.0 }).show(ui);
                }
                DlState::Done(model) => {
                    ui.horizontal(|ui| {
                        Badge::new("fertig").variant(crate::app::soft(Tone::Good)).show(ui);
                        Text::new(d.label.clone()).show(ui);
                        if button(ui, "Chatten") {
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

    fn search(&mut self) {
        let (hub, results, ctx, q) = (self.core.hub.clone(), self.results.clone(), self.core.ctx.clone(), self.query.trim().to_string());
        self.files.set(Loadable::Idle);
        results.set(Loadable::Loading);
        self.core.rt.spawn(async move {
            let r = hub.search(&q, 25).await;
            results.set(match r {
                Ok(hits) => Loadable::Ready(hits),
                Err(e) => Loadable::Failed(e.to_string()),
            });
            ctx.request_repaint();
        });
    }

    fn open_repo(&mut self, repo: String) {
        let (hub, files, ctx) = (self.core.hub.clone(), self.files.clone(), self.core.ctx.clone());
        files.set(Loadable::Loading);
        self.core.rt.spawn(async move {
            let result = async {
                let variants = hub.variants(&repo).await.map_err(|e| e.to_string())?;
                // Der KV-Cache pro Token ist für alle Quantisierungen gleich: ein Kopf reicht.
                let summary = match llmc_hub::pick_variant(&variants, None, None) {
                    Ok(v) => hub.remote_header(&repo, &v.files[0].path).await.map(|h| h.summary()).map_err(|e| e.to_string()),
                    Err(e) => Err(e),
                };
                Ok::<_, String>(RepoFiles { repo: repo.clone(), summary, variants })
            }
            .await;
            files.set(match result {
                Ok(rf) => Loadable::Ready(rf),
                Err(e) => Loadable::Failed(e),
            });
            ctx.request_repaint();
        });
    }

    fn download(&mut self, v: Variant) {
        let (hub, downloads, ctx, core) = (self.core.hub.clone(), self.downloads.clone(), self.core.ctx.clone(), self.core.clone());
        let label = v.files[0].path.rsplit('/').next().unwrap_or(&v.files[0].path).to_string();
        let index = {
            let mut list = downloads.lock();
            list.push(Download { label, have: 0, total: v.total_size(), state: DlState::Running });
            list.len() - 1
        };
        self.core.rt.spawn(async move {
            let mut done_before = 0u64;
            let mut first_path = None;
            for f in &v.files {
                let dest = match llmc_hub::local_path(&v.repo, &f.path) {
                    Ok(d) => d,
                    Err(e) => {
                        downloads.lock()[index].state = DlState::Failed(e);
                        ctx.request_repaint();
                        return;
                    }
                };
                let base = done_before;
                let (dl2, ctx2) = (downloads.clone(), ctx.clone());
                let mut last = std::time::Instant::now();
                let r = hub
                    .download(&v.repo, f, &dest, move |have, _| {
                        if last.elapsed().as_millis() >= 100 {
                            last = std::time::Instant::now();
                            dl2.lock()[index].have = base + have;
                            ctx2.request_repaint();
                        }
                    })
                    .await;
                match r {
                    Ok(p) => {
                        first_path.get_or_insert(p);
                        done_before += f.size;
                        downloads.lock()[index].have = done_before;
                    }
                    Err(e) => {
                        downloads.lock()[index].state = DlState::Failed(e.to_string());
                        ctx.request_repaint();
                        return;
                    }
                }
            }
            let model = format!("{}/{}", llmc_engine::NATIVE, llmc_hub::model_id(&first_path.expect("mindestens eine Datei")));
            downloads.lock()[index].state = DlState::Done(model);
            core.refresh_models();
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
        "llmcraft" => "Eigene GGUF-Dateien (eigene Engine)",
        "llamacpp" => "Über llama-server (optional)",
        "ollama" => "Ollama",
        "lmstudio" => "LM Studio",
        _ => "Weitere",
    }
}
