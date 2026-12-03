//! `llmcraft-cli`: die Kommandozeile von LLM Craft.
//!
//! Jeder Befehl kann mit `--json` maschinenlesbar antworten, damit Skripte und
//! Agenten dasselbe tun können wie ein Mensch.

mod bench;
mod chats;
mod doctor;
mod hub;
mod launch;
mod models;
mod monitor;
mod run;
mod serve;
mod target;
mod ui;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "llmcraft-cli", version, about = "Lokale Sprachmodelle finden, prüfen, laden und ausführen")]
struct Cli {
    /// Ausgabe als JSON (bei `run`: ein Ereignis pro Zeile)
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Prüft Backends, GPU, Speicher und Modellordner und nennt, was fehlt
    Doctor,

    /// Zeigt alle Modelle aller Backends
    Models {
        /// Nur dieses Backend (llmcraft, llamacpp, ollama, lmstudio)
        #[arg(long)]
        backend: Option<String>,
    },

    /// Sucht GGUF-Modelle auf Hugging Face
    Search {
        query: String,
        #[arg(long, default_value_t = 15)]
        limit: u32,
    },

    /// Zeigt die GGUF-Dateien eines Hugging-Face-Repos mit Hardware-Check
    Files {
        /// Repo, z. B. bartowski/Qwen2.5-7B-Instruct-GGUF
        repo: String,
        #[command(flatten)]
        fit: target::FitArgs,
    },

    /// Lädt ein Modell von Hugging Face herunter (fortsetzbar, mit Prüfsumme)
    Pull {
        repo: String,
        /// Quantisierung, z. B. Q4_K_M (Vorgabe: Q4_K_M, sonst die nächstkleinere)
        #[arg(long, conflicts_with = "file")]
        quant: Option<String>,
        /// Genaue Datei im Repo
        #[arg(long)]
        file: Option<String>,
        /// Auch herunterladen, wenn der Hardware-Check abrät
        #[arg(long)]
        force: bool,
    },

    /// Liest die Metadaten einer GGUF-Datei (lokal oder auf Hugging Face, ohne Download)
    Info {
        #[command(flatten)]
        target: target::TargetArgs,
    },

    /// Schätzt, ob ein Modell in den Grafikspeicher passt
    Fit {
        #[command(flatten)]
        target: target::TargetArgs,
        #[command(flatten)]
        fit: target::FitArgs,
    },

    /// Chattet mit einem Modell (ohne --prompt: interaktiv)
    Run(run::RunArgs),

    /// Misst Prompt- und Generierungstempo eines Modells bei mehreren Kontextlängen
    Bench(bench::BenchCliArgs),
    /// Gespeicherte Chats: auflisten, zeigen, löschen (fortsetzen mit `run --chat <nr>`)
    Chats {
        #[command(subcommand)]
        cmd: Option<chats::ChatsCmd>,
    },

    /// Startet einen OpenAI-kompatiblen API-Server (nur localhost, außer mit Token)
    Serve(serve::ServeArgs),

    /// Zeigt laufend die Auslastung von CPU, RAM und GPU und wer sie verursacht
    Monitor(monitor::MonitorArgs),

    /// Startet die Desktop-App
    Ui,

    /// Legt Verknüpfungen für die Desktop-App an (Desktop und Startmenü)
    InstallShortcut {
        /// Verknüpfungen entfernen statt anlegen
        #[arg(long)]
        remove: bool,
        /// Keine Verknüpfung auf dem Desktop
        #[arg(long)]
        no_desktop: bool,
        /// Kein Eintrag im Startmenü
        #[arg(long)]
        no_start_menu: bool,
    },
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let result = match cli.command {
        Cmd::Doctor => doctor::run(cli.json).await,
        Cmd::Models { backend } => models::run(backend, cli.json).await,
        Cmd::Search { query, limit } => hub::search(&query, limit, cli.json).await,
        Cmd::Files { repo, fit } => hub::files(&repo, &fit, cli.json).await,
        Cmd::Pull { repo, quant, file, force } => hub::pull(&repo, quant, file, force, cli.json).await,
        Cmd::Info { target } => target::info(&target, cli.json).await,
        Cmd::Fit { target, fit } => target::fit(&target, &fit, cli.json).await,
        Cmd::Run(args) => run::run(args, cli.json).await,
        Cmd::Bench(args) => bench::run(args, cli.json).await,
        Cmd::Chats { cmd } => chats::run(cmd, cli.json),
        Cmd::Serve(args) => serve::run(args, cli.json).await,
        Cmd::Monitor(args) => monitor::run(args, cli.json),
        Cmd::Ui => launch::run_ui(cli.json),
        Cmd::InstallShortcut { remove, no_desktop, no_start_menu } => {
            launch::install_shortcut(remove, !no_desktop, !no_start_menu, cli.json)
        }
    };
    match result {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("{} {e:#}", ui::red("Fehler:"));
            std::process::exit(1);
        }
    }
}
