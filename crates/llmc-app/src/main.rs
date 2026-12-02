//! LLM Craft: die Desktop-App.
//!
//! Aufgebaut wie die übrigen Crafts auf dem Craft-Framework (`craft-libs`):
//! `ShellApp` über `shell::app::run`, das Fenster als `AppShell` mit
//! Optionsleiste, Statusleiste und Körper. Die Arbeit (Modelle, Downloads,
//! Antworten) machen die Befehle aus `llmc-commands` auf einer Tokio-Laufzeit
//! im Hintergrund; die Oberfläche liest nur geteilte Zustände und fordert bei
//! Änderungen ein neues Bild an.
//!
//! Texte stehen englisch im Code und werden über `llmc-l10n` übersetzt.
//! Abstände und Breiten kommen aus den Theme-Tokens der Suite.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod connect;
mod demo;
mod discover;
mod kit;
mod library;
mod state;
mod system;
mod workbench;

use craft::behavior::placement::Defaults;
use craft::ui::shell::app::AppSpec;

/// Fenstergröße beim ersten Start, in Punkten.
const FIRST_SIZE: [f32; 2] = [1280.0, 820.0];
/// Kleinste Fenstergröße, bei der alle drei Spalten des Chats Platz haben.
const LEAST_SIZE: [f32; 2] = [860.0, 560.0];

fn main() {
    let spec = AppSpec::new("llmcraft", "LLM Craft", Defaults::new(FIRST_SIZE, LEAST_SIZE));
    if let Err(e) = craft::ui::shell::app::run(spec, |ctx| app::App::new(ctx.clone())) {
        eprintln!("LLM Craft could not start: {e}");
        std::process::exit(1);
    }
}
