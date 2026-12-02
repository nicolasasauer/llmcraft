//! Entdecken: GGUF-Modelle auf Hugging Face suchen, die Dateien eines Repos
//! mit Hardware-Ampel prüfen und herunterladen. Die passende Quantisierung
//! wird als Empfehlung markiert.

use crate::app::{button, ghost, primary_icon, soft, Core, Request};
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
use llmc_core::{human_bytes, Fact};
use llmc_gguf::{KvType, ModelSummary};
use llmc_hub::{RepoHit, Variant};
use llmc_hw::{FitInput, Verdict};

pub(crate) struct RepoFiles {
    pub repo: String,
    pub summary: Result<ModelSummary, String>,
    pub variants: Vec<Variant>,
}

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
}

const CONTEXTS: [u32; 6] = [2048, 4096, 8192, 16384, 32768, 65536];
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
        let in_repo = !matches!(&*self.files.lock(), Loadable::Idle);
        if in_repo {
            if ghost(ui, "chevron_left", "Zurück zu den Ergebnissen") {
                self.files.set(Loadable::Idle);
                return;
            }
            ui.add_space(8.0);
            self.downloads_ui(ui);
            self.files_ui(ui);
            return;
        }

        kit::page_header(ui, "Entdecken", "GGUF-Modelle auf Hugging Face finden, prüfen und herunterladen", 0.0, |_| {});

        let mut go = false;
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 110.0).max(200.0);
            ui.allocate_ui(egui::vec2(w, 36.0), |ui| {
                let out = TextField::search("Suche", Bind::bound(&mut self.query))
                    .placeholder("Modell suchen, z. B. qwen3, gemma, mistral")
                    .submits()
                    .sizing(Sizing::FillWidth)
                    .show(ui);
                go |= out.submitted;
            });
            go |= primary_icon(ui, "search", "Suchen", !self.query.trim().is_empty());
        });
        ui.add_space(8.0);
        ui.horizontal_wrapped(|ui| {
            Text::new("Beliebt:").role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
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
            Loadable::Idle => {
                kit::empty_state(
                    ui,
                    "search",
                    "Was möchtest du ausprobieren?",
                    "Suche nach einem Modell. LLM Craft zeigt zu jeder Datei, ob sie in deinen Grafikspeicher passt, und empfiehlt die beste Quantisierung für deine Hardware.",
                    |_| {},
                );
            }
            Loadable::Loading => {
                ui.vertical_centered(|ui| {
                    ui.add_space(40.0);
                    Spinner::new().show(ui);
                });
            }
            Loadable::Failed(e) => {
                Notice::new(Tone::Bad, format!("Suche fehlgeschlagen: {e}")).show(ui);
            }
            Loadable::Ready(hits) => {
                kit::section_title(ui, &format!("{} Treffer", hits.len()));
                if hits.is_empty() {
                    Text::new("Keine GGUF-Repos gefunden. Ein anderer Suchbegriff?").shade(craft::ui::display::Shade::Muted).show(ui);
                }
                let mut open = None;
                kit::card(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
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
        let entries: Vec<Entry<u32>> = CONTEXTS.iter().map(|&c| Entry::new(c, format!("{} Tokens", short_tokens(c as u64)))).collect();
        let hw = self.core.hw.get();
        let gpu = hw.as_ref().and_then(|h| h.gpus.primary().cloned());
        let vram_free = gpu.as_ref().map(|g| g.vram_free_bytes()).unwrap_or_else(|| Fact::unknown("keine GPU erkannt"));
        let ram = hw.as_ref().map(|h| h.memory.available_bytes.clone()).unwrap_or_else(|| Fact::unknown("noch nicht gelesen"));

        let mut download: Option<Variant> = None;
        {
            let files = self.files.lock();
            match &*files {
                Loadable::Loading => {
                    ui.vertical_centered(|ui| {
                        ui.add_space(40.0);
                        Spinner::new().show(ui);
                        Text::new("Dateien und Modellkopf werden gelesen …").shade(craft::ui::display::Shade::Muted).show(ui);
                    });
                }
                Loadable::Failed(e) => {
                    Notice::new(Tone::Bad, e.clone()).show(ui);
                }
                Loadable::Idle => {}
                Loadable::Ready(rf) => {
                    let (owner, name) = rf.repo.split_once('/').unwrap_or(("", &rf.repo));
                    let subtitle = match &rf.summary {
                        Ok(s) => {
                            let mut parts = vec![format!("von {owner}")];
                            if let Some(a) = s.architecture.get() {
                                parts.push(a.clone());
                            }
                            if let Some(p) = s.size_label.get() {
                                parts.push(p.clone());
                            }
                            if let Some(c) = s.context_length.get() {
                                parts.push(format!("Kontext bis {}", short_tokens(*c)));
                            }
                            parts.join(" · ")
                        }
                        Err(_) => format!("von {owner}"),
                    };
                    kit::page_header(ui, name, &subtitle, 0.0, |_| {});
                    if let Err(e) = &rf.summary {
                        Notice::new(Tone::Warn, format!("Modellkopf nicht lesbar, daher kein Hardware-Check: {e}")).show(ui);
                        ui.add_space(kit::GAP);
                    }

                    // Einstellungen für den Check
                    kit::card(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.vertical(|ui| {
                                Text::new("Geplante Kontextlänge").role(craft::theme::TypeRole::Label).show(ui);
                                Select::new("Kontext", Bind::bound(&mut self.ctx_len), &entries).show(ui);
                            });
                            ui.add_space(24.0);
                            ui.vertical(|ui| {
                                Text::new("Grafikkarte").role(craft::theme::TypeRole::Label).show(ui);
                                Text::new(match &gpu {
                                    Some(g) => format!("{} · {} frei", g.name, vram_free.explain(|b| human_bytes(*b))),
                                    None => "keine GPU erkannt – Modelle laufen auf der CPU".into(),
                                })
                                .shade(craft::ui::display::Shade::Muted)
                                .show(ui);
                            });
                        });
                    });
                    ui.add_space(kit::GAP);

                    // Bewertung jeder Variante
                    let rated: Vec<(&Variant, Option<llmc_hw::FitReport>)> = rf
                        .variants
                        .iter()
                        .map(|v| {
                            let rep = match (&v.auxiliary, &rf.summary) {
                                (None, Ok(s)) => Some(llmc_hw::estimate(&FitInput {
                                    weights_bytes: v.total_size(),
                                    kv_bytes_per_token: s.kv_bytes_per_token(KvType::F16),
                                    context_length: self.ctx_len as u64,
                                    vram_free_bytes: vram_free.clone(),
                                    ram_available_bytes: ram.clone(),
                                })),
                                _ => None,
                            };
                            (v, rep)
                        })
                        .collect();
                    let recommended = recommend(&rated);

                    kit::section_title(ui, "Dateien");
                    kit::card(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        for (i, (v, rep)) in rated.iter().enumerate() {
                            if i > 0 {
                                kit::divider(ui);
                            }
                            if variant_row(ui, v, rep.as_ref(), recommended == Some(i)) {
                                download = Some((*v).clone());
                            }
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
        kit::section_title(ui, "Downloads");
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
                                Text::new(format!("{} von {} · {:.0} %", human_bytes(d.have), human_bytes(d.total), frac * 100.0))
                                    .role(craft::theme::TypeRole::Caption)
                                    .shade(craft::ui::display::Shade::Muted)
                                    .show(ui);
                                ui.add_space(4.0);
                                Progress::new(frac).show(ui);
                            }
                            DlState::Done(_) => {
                                Text::new(format!("fertig · {}", human_bytes(d.total))).role(craft::theme::TypeRole::Caption).tone(Tone::Good).show(ui);
                            }
                            DlState::Failed(e) => {
                                Text::new(e.clone()).role(craft::theme::TypeRole::Caption).tone(Tone::Bad).show(ui);
                            }
                        }
                    });
                    if let DlState::Done(model) = &d.state {
                        if primary_icon(ui, "note", "Chatten", true) {
                            self.core.ask(Request::Chat(model.clone()));
                        }
                    }
                });
            }
            if list.iter().any(|d| !matches!(d.state, DlState::Running)) {
                ui.add_space(6.0);
                if button(ui, "Erledigte ausblenden") {
                    clear = true;
                }
            }
        });
        if clear {
            self.downloads.lock().retain(|d| matches!(d.state, DlState::Running));
        }
        ui.add_space(kit::GAP);
    }

    pub(crate) fn search(&mut self) {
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
            let model = format!("llamacpp/{}", llmc_hub::model_id(&first_path.expect("mindestens eine Datei")));
            downloads.lock()[index].state = DlState::Done(model);
            core.refresh_models();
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
                    Badge::new("geschützt").variant(soft(Tone::Warn)).tooltip("Zugang auf huggingface.co freischalten und HF_TOKEN setzen").show(ui);
                }
            });
        });
    })
    .clicked()
}

/// Eine Datei-Variante mit Ampel. Liefert `true`, wenn geladen werden soll.
fn variant_row(ui: &mut Ui, v: &Variant, rep: Option<&llmc_hw::FitReport>, recommended: bool) -> bool {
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
                        Text::new(format!("{} Teile", v.files.len())).role(craft::theme::TypeRole::Caption).shade(craft::ui::display::Shade::Muted).show(ui);
                    }
                });
                ui.allocate_ui_with_layout(egui::vec2(90.0, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
                    ui.set_width(90.0);
                    Text::new(human_bytes(v.total_size())).show(ui);
                });
                match (&v.auxiliary, rep) {
                    (Some(kind), _) => {
                        Text::new(format!("Hilfsdatei: {kind}")).shade(craft::ui::display::Shade::Muted).show(ui);
                    }
                    (None, Some(rep)) => {
                        let tip = format!("Bedarf {} · {}", rep.total_bytes.explain(|b| human_bytes(*b)), rep.reason.clone().unwrap_or_default());
                        Badge::new(rep.verdict.label()).variant(soft(verdict_tone(rep.verdict))).tooltip(tip).show(ui);
                        if recommended {
                            Badge::new("Empfohlen").variant(craft::theme::variant::Variant::look(craft::theme::variant::Emphasis::Solid, Tone::Accent)).tooltip("Die größte Quantisierung, die in deinen Grafikspeicher passt").show(ui);
                        }
                    }
                    (None, None) => {
                        Text::new("—").shade(craft::ui::display::Shade::Muted).show(ui);
                    }
                }
                if v.auxiliary.is_none() {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let b = Button::new("Laden").icon(kit::icon("arrow_down"));
                        let b = if recommended { b.variant(craft::theme::variant::Variant::PRIMARY) } else { b };
                        go = b.show(ui).clicks > 0;
                    });
                }
            });
        });
    go
}

/// Die größte Variante, die passt; sonst die kleinste, die knapp passt.
fn recommend(rated: &[(&Variant, Option<llmc_hw::FitReport>)]) -> Option<usize> {
    let pick = |want: Verdict, largest: bool| {
        let it = rated.iter().enumerate().filter(|(_, (_, r))| r.as_ref().is_some_and(|r| r.verdict == want));
        if largest {
            it.max_by_key(|(_, (v, _))| v.total_size()).map(|(i, _)| i)
        } else {
            it.min_by_key(|(_, (v, _))| v.total_size()).map(|(i, _)| i)
        }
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
