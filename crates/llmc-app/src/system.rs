//! System: was `llmcraft-cli doctor` prüft, als Ansicht, dazu die Einstellungen,
//! die für die ganze App gelten (Sprache, Modellordner, Hugging-Face-Token).

use crate::app::{Core, button, gap, primary, row, soft};
use crate::state::{Loadable, Shared};
use craft::theme::TypeRole;
use craft::theme::variant::Tone;
use craft::ui::contract::{Bind, Entry, Gap, Props as _, Show as _, Sizing};
use craft::ui::display::{Badge, Shade, Spinner, Text};
use craft::ui::notices::Notice;
use craft::ui::pickers::Select;
use craft::ui::text::TextField;
use egui::Ui;
use llmc_commands::secrets::{self, TokenSource};
use llmc_commands::{SettingsReport, SettingsSetArgs};
use llmc_core::human_bytes;
use llmc_l10n::{f, t};

pub struct System {
    core: Core,
    language: String,
    models_dir: String,
    token: String,
    /// Ergebnis der letzten Änderung an Einstellungen oder Token.
    saved: Shared<Loadable<SettingsReport>>,
    token_error: Shared<Option<String>>,
}

impl System {
    pub fn new(core: Core) -> Self {
        let prefs = core.cmd.settings.get();
        System {
            core,
            language: prefs.general.language,
            models_dir: prefs.models.dir,
            token: String::new(),
            saved: Shared::default(),
            token_error: Shared::default(),
        }
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            self.backends(ui);
            gap(ui, Gap::Section);
            self.hardware(ui);
            gap(ui, Gap::Section);
            self.folders(ui);
            gap(ui, Gap::Section);
            self.hugging_face(ui);
            gap(ui, Gap::Section);
            self.language(ui);
        });
    }

    fn backends(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            Text::new(t("Backends")).role(TypeRole::Heading).show(ui);
            if button(ui, t("Check again")) {
                self.core.refresh_report();
                self.core.refresh_models();
            }
        });
        match self.core.report.get() {
            Loadable::Ready(report) => {
                for b in &report.backends {
                    ui.horizontal(|ui| {
                        if b.reachable {
                            Badge::new(t("ready")).variant(soft(Tone::Good)).show(ui);
                        } else if b.backend != llmc_engine::NATIVE {
                            // Fremde Backends sind optional; ohne sie läuft alles weiter.
                            Badge::new(t("optional")).variant(soft(Tone::Neutral)).show(ui);
                        } else {
                            Badge::new(t("missing")).variant(soft(Tone::Warn)).show(ui);
                        }
                        let version = b.version.clone().map(|v| format!(" {v}")).unwrap_or_default();
                        Text::new(format!("{}{version}", b.backend)).role(TypeRole::BodyStrong).show(ui);
                        if let Some(m) = &b.message {
                            Text::new(m.clone()).shade(Shade::Muted).show(ui);
                        }
                    });
                    if let Some(h) = &b.hint {
                        Notice::new(Tone::Info, h.clone()).show(ui);
                    }
                }
            }
            Loadable::Failed(e) => {
                Notice::new(Tone::Bad, e).show(ui);
            }
            _ => {
                Spinner::new().show(ui);
            }
        }
    }

    fn hardware(&mut self, ui: &mut Ui) {
        Text::new(t("Hardware")).role(TypeRole::Heading).show(ui);
        let Some(hw) = self.core.hw.get() else {
            Spinner::new().show(ui);
            return;
        };
        if hw.gpus.gpus.is_empty() {
            Notice::new(Tone::Warn, f("no GPU found: {reason}", &[("reason", &hw.gpus.note.clone().unwrap_or_default())])).show(ui);
        }
        let primary = hw.gpus.primary().map(|g| g.name.clone());
        for g in &hw.gpus.gpus {
            ui.horizontal(|ui| {
                Text::new(g.name.clone()).role(TypeRole::BodyStrong).show(ui);
                if Some(&g.name) == primary.as_ref() && hw.gpus.gpus.len() > 1 {
                    Badge::new(t("inference GPU")).variant(soft(Tone::Accent)).show(ui);
                }
            });
            let line = f(
                "{total} VRAM, {used} in use, {shared} in system RAM · source: {source}",
                &[
                    ("total", &g.vram_total_bytes.show(|b| human_bytes(*b))),
                    ("used", &g.vram_used_bytes.explain(|b| human_bytes(*b))),
                    ("shared", &g.shared_used_bytes.explain(|b| human_bytes(*b))),
                    ("source", &g.source.to_string()),
                ],
            );
            Text::new(line).shade(Shade::Muted).show(ui);
        }
        gap(ui, Gap::Stack);
        let line = f(
            "Main memory: {free} free of {total}",
            &[("free", &hw.memory.available_bytes.explain(|b| human_bytes(*b))), ("total", &hw.memory.total_bytes.show(|b| human_bytes(*b)))],
        );
        Text::new(line).show(ui);
    }

    fn folders(&mut self, ui: &mut Ui) {
        Text::new(t("Folders")).role(TypeRole::Heading).show(ui);
        if let Some(report) = self.core.report.get().ready() {
            Text::new(f("Model folder: {path}", &[("path", &report.models_dir)])).show(ui);
            for d in &report.shared_dirs {
                Text::new(f("also used: {path}", &[("path", d)])).shade(Shade::Muted).show(ui);
            }
            Text::new(f("Chats: {path}", &[("path", &report.chats_dir)])).shade(Shade::Muted).show(ui);
            match &report.settings_file {
                Some(p) => Text::new(f("Settings: {path}", &[("path", p)])).shade(Shade::Muted).show(ui),
                None => Text::new(t("settings are kept in memory only")).shade(Shade::Muted).show(ui),
            };
        }
        gap(ui, Gap::Stack);
        Text::new(t("Download models to")).role(TypeRole::Label).show(ui);
        let (submitted, clicked) = row(
            ui,
            1.5,
            |ui| {
                TextField::new(t("Download models to"), Bind::bound(&mut self.models_dir))
                    .placeholder(t("empty: the shared model folder of the Craft suite"))
                    .sizing(Sizing::FillWidth)
                    .show(ui)
                    .submitted
            },
            |ui| button(ui, t("Apply")),
        );
        if submitted || clicked {
            let models_dir = Some(self.models_dir.clone());
            self.set(SettingsSetArgs { models_dir, ..Default::default() });
        }
        match self.saved.get() {
            Loadable::Failed(e) => {
                Notice::new(Tone::Bad, e).show(ui);
            }
            Loadable::Ready(report) => {
                for p in &report.problems {
                    Notice::new(Tone::Warn, p.clone()).show(ui);
                }
            }
            _ => {}
        }
    }

    fn hugging_face(&mut self, ui: &mut Ui) {
        Text::new("Hugging Face").role(TypeRole::Heading).show(ui);
        let report = self.core.report.get();
        let Some(report) = report.ready() else {
            Spinner::new().show(ui);
            return;
        };
        match &report.huggingface_error {
            None => {
                Text::new(t("reachable")).shade(Shade::Muted).show(ui);
            }
            Some(e) => {
                Notice::new(Tone::Warn, f("not reachable: {reason}", &[("reason", e)])).show(ui);
            }
        }
        let source = report.hf_token.source;
        ui.horizontal(|ui| {
            match source {
                TokenSource::Environment => Text::new(t("token from HF_TOKEN (for gated repos)")).show(ui),
                TokenSource::Keychain => Text::new(t("token from the keychain (for gated repos)")).show(ui),
                TokenSource::None => Text::new(t("no Hugging Face token is set")).show(ui),
            };
            if source == TokenSource::Keychain && button(ui, t("Remove token")) {
                self.clear_token();
            }
        });
        if let Some(e) = &report.hf_token.keychain_error {
            Text::new(f("the keychain cannot be read: {reason}", &[("reason", e)])).shade(Shade::Muted).show(ui);
        }
        if source != TokenSource::Environment {
            gap(ui, Gap::Stack);
            let has_token = !self.token.trim().is_empty();
            let (submitted, clicked) = row(
                ui,
                2.5,
                |ui| {
                    TextField::new(t("Hugging Face token"), Bind::bound(&mut self.token))
                        .masked()
                        .placeholder(t("for gated repos such as Llama or Gemma"))
                        .sizing(Sizing::FillWidth)
                        .show(ui)
                        .submitted
                },
                |ui| primary(ui, t("Store in keychain"), has_token),
            );
            if (submitted || clicked) && has_token {
                self.store_token();
            }
        }
        if let Some(e) = self.token_error.get() {
            Notice::new(Tone::Bad, e).show(ui);
        }
    }

    fn language(&mut self, ui: &mut Ui) {
        Text::new(t("Language")).role(TypeRole::Heading).show(ui);
        let mut entries = vec![Entry::new("auto".to_string(), t("like the system"))];
        entries.extend(llmc_l10n::languages().into_iter().map(|(code, name)| Entry::new(code, name)));
        let before = self.language.clone();
        Select::new(t("Language"), Bind::bound(&mut self.language), &entries).show(ui);
        if self.language != before {
            // Sofort umschalten; gespeichert wird über `settings.set`.
            llmc_l10n::set_language(&self.language);
            let language = Some(self.language.clone());
            self.set(SettingsSetArgs { language, ..Default::default() });
        }
    }

    /// `settings.set`
    fn set(&mut self, args: SettingsSetArgs) {
        let core = self.core.clone();
        self.core.load(&self.saved, move |cmd| async move {
            let report = llmc_commands::settings_set(&cmd, args).await;
            // Der Modellordner kann sich geändert haben.
            core.refresh_models();
            core.refresh_report();
            report
        });
    }

    /// Legt das Token im Schlüsselbund ab. Das ist bewusst kein Befehl des Registers:
    /// Ein Token soll nicht durch die Hände eines Agenten gehen.
    fn store_token(&mut self) {
        let token = std::mem::take(&mut self.token);
        let (core, error) = (self.core.clone(), self.token_error.clone());
        self.core.rt.spawn_blocking(move || {
            error.set(secrets::set_hf_token(&token).err());
            core.refresh_report();
            core.ctx.request_repaint();
        });
    }

    /// `hub.token.clear`
    fn clear_token(&mut self) {
        let (core, error) = (self.core.clone(), self.token_error.clone());
        self.core.rt.spawn(async move {
            error.set(secrets::token_clear(&core.cmd, Default::default()).await.err().map(|e| e.message));
            core.refresh_report();
            core.ctx.request_repaint();
        });
    }
}
