//! Verbinden: LLM Craft für andere Programme öffnen. Der API-Server lässt
//! Programme, die die OpenAI-Schnittstelle sprechen, die lokalen Modelle
//! nutzen; der MCP-Zugang lässt KI-Agenten LLM Craft bedienen. Beides ist aus,
//! bis man es hier einschaltet oder einrichtet.

use crate::app::{Core, button, ghost, primary_icon, soft};
use crate::kit;
use craft::theme::TypeRole;
use craft::theme::variant::Tone;
use craft::ui::contract::{Bind, Props as _, Show as _, Sizing};
use craft::ui::display::{Badge, Shade, Text};
use craft::ui::notices::Notice;
use craft::ui::text::TextField;
use egui::Ui;
use llmc_l10n::{f, t};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

/// Der Port, auf dem der API-Server ohne andere Angabe lauscht.
const DEFAULT_PORT: u16 = 11500;
/// Breite des Felds für den Port.
const PORT_FIELD_W: f32 = 110.0;

pub struct Connect {
    core: Core,
    port: String,
    /// Der laufende API-Server (`llmcraft-cli serve`) und sein Port.
    server: Option<(Child, u16)>,
    error: Option<String>,
}

/// Die Kommandozeile liegt neben der App.
fn cli_path() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let cli = exe.parent()?.join(if cfg!(windows) { "llmcraft-cli.exe" } else { "llmcraft-cli" });
    cli.is_file().then_some(cli)
}

/// Ein Pfad so, wie man ihn in eine Kommandozeile schreibt.
fn quoted(path: &str) -> String {
    if path.contains(' ') { format!("\"{path}\"") } else { path.to_string() }
}

impl Connect {
    pub fn new(core: Core) -> Self {
        Connect { core, port: DEFAULT_PORT.to_string(), server: None, error: None }
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        egui::ScrollArea::vertical().id_salt("connect").auto_shrink([false, false]).show(ui, |ui| {
            egui::Frame::new().inner_margin(egui::Margin::same(kit::PAGE_PAD)).show(ui, |ui| {
                ui.set_width(ui.available_width());
                kit::page_header(ui, t("Connect"), t("Let other programs and AI agents use your local models"), 0.0, |_| {});
                self.api_server(ui);
                ui.add_space(kit::GAP);
                self.agents(ui);
            });
        });
    }

    /// Ob der Server noch läuft; ein beendeter wird hier bemerkt.
    fn running_port(&mut self) -> Option<u16> {
        let (child, port) = self.server.as_mut()?;
        match child.try_wait() {
            Ok(None) => Some(*port),
            _ => {
                self.server = None;
                self.error = Some(t("The API server has stopped. The port may be in use by another program.").to_string());
                None
            }
        }
    }

    fn start(&mut self) {
        self.error = None;
        let Ok(port) = self.port.trim().parse::<u16>() else {
            self.error = Some(t("The port must be a number between 1 and 65535.").to_string());
            return;
        };
        let Some(cli) = cli_path() else {
            self.error = Some(t("llmcraft-cli was not found next to the app; the API server is part of it.").to_string());
            return;
        };
        let mut cmd = Command::new(cli);
        cmd.args(["serve", "--port", &port.to_string()]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // CREATE_NO_WINDOW: kein Konsolenfenster neben der App.
            cmd.creation_flags(0x0800_0000);
        }
        match cmd.spawn() {
            Ok(child) => self.server = Some((child, port)),
            Err(e) => self.error = Some(f("The API server could not be started: {reason}", &[("reason", &e.to_string())])),
        }
    }

    /// Beendet den API-Server; auch beim Schließen der App.
    pub fn stop(&mut self) {
        if let Some((mut child, _)) = self.server.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    fn api_server(&mut self, ui: &mut Ui) {
        let running = self.running_port();
        kit::card(ui, |ui| {
            ui.horizontal(|ui| {
                Text::new(t("API server")).role(TypeRole::Heading).show(ui);
                match running {
                    Some(_) => Badge::new(t("running")).variant(soft(Tone::Good)).show(ui),
                    None => Badge::new(t("off")).variant(soft(Tone::Neutral)).show(ui),
                };
            });
            help(
                ui,
                t(
                    "Programs that speak the OpenAI interface (editors, chat front ends, your own scripts) can use your local models through it. It only listens on this computer; nothing is reachable from the network.",
                ),
            );
            ui.add_space(kit::GAP);
            match running {
                Some(port) => {
                    let url = format!("http://127.0.0.1:{port}/v1");
                    copy_row(ui, t("Address (base URL) to enter in the other program"), &url);
                    help(ui, t("As the API key, enter anything; as the model, a name from the library such as llmcraft/…"));
                    ui.add_space(kit::GAP / 2.0);
                    if button(ui, t("Stop the server")) {
                        self.stop();
                    }
                }
                None => {
                    Text::new(t("Port")).role(TypeRole::Label).show(ui);
                    ui.horizontal(|ui| {
                        ui.allocate_ui(egui::vec2(PORT_FIELD_W, ui.spacing().interact_size.y), |ui| {
                            TextField::new(t("Port"), Bind::bound(&mut self.port)).sizing(Sizing::FillWidth).show(ui);
                        });
                        if primary_icon(ui, "link", t("Start the server"), true) {
                            self.start();
                        }
                    });
                    help(ui, t("The number other programs use to find the server. Keep the default unless another program already uses it."));
                }
            }
            if let Some(e) = &self.error {
                ui.add_space(kit::GAP / 2.0);
                Notice::new(Tone::Warn, e.clone()).show(ui);
            }
        });
    }

    fn agents(&mut self, ui: &mut Ui) {
        let report = self.core.report.get();
        kit::card(ui, |ui| {
            Text::new(t("AI agents (MCP)")).role(TypeRole::Heading).show(ui);
            help(
                ui,
                t(
                    "An AI agent such as Claude Code can operate LLM Craft: list models, download them, and ask a local model. The agent may only read and write in the folders you name; everything else is refused.",
                ),
            );
            ui.add_space(kit::GAP);
            let Some(cli) = cli_path() else {
                Notice::new(Tone::Warn, t("llmcraft-cli was not found next to the app; agents connect through it.")).show(ui);
                return;
            };
            let Some(r) = report.ready() else {
                help(ui, t("Reading the folders…"));
                return;
            };
            let cli = quoted(&cli.display().to_string());
            let models = quoted(&r.models_dir);
            let chats = quoted(&r.chats_dir);
            let command = format!("{cli} mcp --automation-read-root {models} --automation-write-root {models} --automation-write-root {chats}");
            copy_row(ui, t("For Claude Code, run this once in a terminal"), &format!("claude mcp add llmcraft -- {command}"));
            ui.add_space(kit::GAP / 2.0);
            copy_row(ui, t("For other agents, the command that starts the MCP server"), &command);
            help(
                ui,
                t(
                    "The agent may read the model folder, and write to the model folder (downloads) and the chat folder (stored chats). Both folders must exist; download a model or send a message once to create them.",
                ),
            );
        });
    }
}

/// Eine Erklärung unter einer Einstellung.
fn help(ui: &mut Ui, text: &str) {
    Text::new(text.to_string()).role(TypeRole::Caption).shade(Shade::Muted).show(ui);
}

/// Ein Text zum Kopieren, mit Beschriftung.
fn copy_row(ui: &mut Ui, label: &str, value: &str) {
    Text::new(label.to_string()).role(TypeRole::Label).show(ui);
    kit::well(ui, |ui| {
        ui.add(egui::Label::new(egui::RichText::new(value).monospace()).selectable(true).wrap());
    });
    ui.push_id(value, |ui| {
        if ghost(ui, "copy", t("Copy")) {
            ui.ctx().copy_text(value.to_string());
        }
    });
}
