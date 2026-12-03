//! LLM Craft: die Desktop-App.
//!
//! Aufgebaut wie die übrigen Crafts auf dem Craft-Framework (`craft-libs`):
//! `ShellApp` über `shell::app::run`, das Fenster als `AppShell` mit
//! Optionsleiste, Statusleiste und Körper. Die Arbeit (Modelle, Downloads,
//! Antworten) läuft auf einer Tokio-Laufzeit im Hintergrund; die Oberfläche
//! liest nur geteilte Zustände und fordert bei Änderungen ein neues Bild an.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod chart;
mod home;
mod library;
mod markdown;
mod monitor;
mod state;
mod system;
mod workbench;

use craft::behavior::placement::Defaults;
use craft::ui::shell::app::AppSpec;

fn main() {
    let spec = AppSpec::new("llmcraft", "LLM Craft", Defaults::new([1280.0, 820.0], [860.0, 560.0]));
    if let Err(e) = craft::ui::shell::app::run(spec, |ctx| app::App::new(ctx.clone())) {
        eprintln!("LLM Craft konnte nicht starten: {e}");
        std::process::exit(1);
    }
}
