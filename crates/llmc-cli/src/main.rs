//! `llmcraft-cli`: die Kommandozeile von LLM Craft.
//!
//! Jeder Befehl kann mit `--json` maschinenlesbar antworten, damit Skripte und
//! Agenten dasselbe tun können wie ein Mensch. Die Arbeit machen die Befehle
//! aus `llmc-commands`; hier werden sie nur aufgerufen und ihr Ergebnis für
//! Menschen dargestellt.

mod doctor;
mod hub;
mod launch;
mod models;
mod run;
mod serve;
mod store;
mod target;
mod ui;

use clap::{Parser, Subcommand};
use llmc_commands::{Ctx, PullArgs};
use llmc_l10n::t;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "llmcraft-cli", version, about = "Find, check, load and run local language models")]
struct Cli {
    /// Answer as JSON (for `run`: one event per line)
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Checks backends, GPU, memory and the model folders and names what is missing
    Doctor,

    /// Shows the models of every backend
    Models {
        /// Only this backend (llmcraft, llamacpp, ollama, lmstudio)
        #[arg(long)]
        backend: Option<String>,
    },

    /// Searches GGUF models on Hugging Face
    Search {
        query: String,
        #[arg(long, default_value_t = 15)]
        limit: u32,
    },

    /// Shows the GGUF files of a Hugging Face repo with a hardware check
    Files {
        /// The repo, e.g. bartowski/Qwen2.5-7B-Instruct-GGUF
        repo: String,
        #[command(flatten)]
        fit: target::FitArgs,
    },

    /// Downloads a model from Hugging Face (resumable, with a checksum)
    Pull {
        repo: String,
        /// The quantization, e.g. Q4_K_M (default: Q4_K_M, otherwise the next smaller one)
        #[arg(long, conflicts_with = "file")]
        quant: Option<String>,
        /// The exact file in the repo
        #[arg(long)]
        file: Option<String>,
        /// Download even when the hardware check advises against it
        #[arg(long)]
        force: bool,
    },

    /// Reads the metadata of a GGUF file (local or on Hugging Face, without downloading it)
    Info {
        #[command(flatten)]
        target: target::TargetArgs,
    },

    /// Estimates whether a model fits into graphics memory
    Fit {
        #[command(flatten)]
        target: target::TargetArgs,
        #[command(flatten)]
        fit: target::FitArgs,
    },

    /// Shows what a model needs with given settings, before it is loaded
    Plan {
        /// The model: backend/id or a unique name
        model: String,
        /// Context length in tokens (default 8192)
        #[arg(long)]
        ctx: Option<u32>,
        /// How much of the model goes to the GPU: auto, max, off
        #[arg(long, default_value = "auto", value_parser = run::parse_gpu)]
        gpu: llmc_core::GpuMode,
    },

    /// Picks the settings that use this computer best for a model
    Optimize {
        /// The model: backend/id or a unique name
        model: String,
    },

    /// Lists hand-picked models to start with, rated for this computer
    Starters,

    /// Chats with a model (without --prompt: interactively)
    Run(run::RunArgs),

    /// Lists, shows and deletes stored chats
    Chats {
        #[command(subcommand)]
        command: Option<store::ChatsCmd>,
    },

    /// Shows and changes the settings
    Settings {
        #[command(subcommand)]
        command: Option<store::SettingsCmd>,
    },

    /// The Hugging Face token for gated repos, kept in the system keychain
    Token {
        #[command(subcommand)]
        command: Option<store::TokenCmd>,
    },

    /// Starts an OpenAI-compatible API server (localhost only, unless a token is set)
    Serve(serve::ServeArgs),

    /// Serves MCP over stdio for AI agents; file access is confined to the given roots
    Mcp {
        /// A folder agents may read from (repeatable; at least one is required)
        #[arg(long = "automation-read-root", required = true, value_name = "DIR")]
        read_roots: Vec<PathBuf>,
        /// A folder agents may write to (repeatable; at least one is required)
        #[arg(long = "automation-write-root", required = true, value_name = "DIR")]
        write_roots: Vec<PathBuf>,
    },

    /// Lists every command of the command registry
    Commands,

    /// Runs a command of the registry with JSON parameters and prints its JSON result
    Call {
        /// The command id, e.g. models.list
        id: String,
        /// The parameters as JSON; `-` reads them from stdin
        #[arg(long)]
        args: Option<String>,
    },

    /// Starts the desktop app
    Ui,

    /// Creates shortcuts for the desktop app (desktop and start menu)
    InstallShortcut {
        /// Remove the shortcuts instead of creating them
        #[arg(long)]
        remove: bool,
        /// No shortcut on the desktop
        #[arg(long)]
        no_desktop: bool,
        /// No entry in the start menu
        #[arg(long)]
        no_start_menu: bool,
    },
}

fn main() {
    let cli = Cli::parse();

    // Der MCP-Server hat seine eigene Laufzeit und startet nicht ohne Roots.
    if let Cmd::Mcp { read_roots, write_roots } = &cli.command {
        match llmc_mcp::roots(read_roots, write_roots) {
            Ok(roots) => std::process::exit(llmc_mcp::serve(roots)),
            Err(e) => {
                eprintln!("llmcraft-cli mcp: {e}");
                std::process::exit(2);
            }
        }
    }

    let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("llmcraft-cli: {e}");
            std::process::exit(1);
        }
    };
    let code = rt.block_on(run(cli));
    std::process::exit(code);
}

async fn run(cli: Cli) -> i32 {
    let ctx = Ctx::with_defaults();
    llmc_l10n::set_language(&ctx.settings.get().general.language);
    let json = cli.json;
    let result = match cli.command {
        Cmd::Doctor => doctor::run(&ctx, json).await,
        Cmd::Models { backend } => models::run(&ctx, backend, json).await,
        Cmd::Search { query, limit } => hub::search(&ctx, query, limit, json).await,
        Cmd::Files { repo, fit } => hub::files(&ctx, repo, fit.ctx, fit.kv, json).await,
        Cmd::Pull { repo, quant, file, force } => hub::pull(&ctx, PullArgs { repo, quant, file, force }, json).await,
        Cmd::Info { target } => target::info(&ctx, target, json).await,
        Cmd::Fit { target, fit } => target::fit(&ctx, target, fit, json).await,
        Cmd::Plan { model, ctx: context, gpu } => target::plan(&ctx, model, context, gpu, json).await,
        Cmd::Optimize { model } => target::optimize(&ctx, model, json).await,
        Cmd::Starters => target::starters(&ctx, json).await,
        Cmd::Run(args) => run::run(&ctx, args, json).await,
        Cmd::Chats { command } => store::chats(&ctx, command, json).await,
        Cmd::Settings { command } => store::settings(&ctx, command, json).await,
        Cmd::Token { command } => store::token(&ctx, command, json).await,
        Cmd::Serve(args) => serve::run(&ctx, args, json).await,
        Cmd::Commands => store::commands(json),
        Cmd::Call { id, args } => store::call(&ctx, &id, args).await,
        Cmd::Ui => launch::run_ui(json),
        Cmd::InstallShortcut { remove, no_desktop, no_start_menu } => launch::install_shortcut(remove, !no_desktop, !no_start_menu, json),
        // Oben behandelt, bevor die Laufzeit startet.
        Cmd::Mcp { .. } => Ok(2),
    };
    match result {
        Ok(code) => code,
        Err(e) => {
            eprintln!("{} {e:#}", ui::red(t("Error:")));
            1
        }
    }
}
