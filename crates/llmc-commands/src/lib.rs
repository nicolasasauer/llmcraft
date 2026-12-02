//! Befehlsregister von LLM Craft.
//!
//! Leitprinzip wie in DeckCraft: *Jede Aktion ist ein Befehl.* CLI, Desktop-App
//! und MCP-Server greifen auf dasselbe Register zu. Was ein Mensch kann, kann
//! damit auch ein Agent, und umgekehrt.
//!
//! Jeder Befehl gibt es zweimal:
//! * als typisierte Funktion (`doctor(&ctx, DoctorArgs)` → [`DoctorReport`]) für
//!   Rust-Aufrufer ohne Umweg über JSON,
//! * als Eintrag im [`Registry`] (`run("app.doctor", json, &ctx)`) für CLI-JSON,
//!   MCP und Skripte. Der Eintrag ruft die typisierte Funktion auf.
//!
//! Befehle schreiben nie nach stdout. Lange Befehle melden Fortschritt über
//! [`Ctx::progress`] und lassen sich über [`Ctx::cancel`] oder durch Fallenlassen
//! der Future abbrechen. Unsichere Werte reisen als [`llmc_core::Fact`].

pub mod bench;
mod chat;
mod doctor;
mod embed;
mod gguf;
mod hub;
mod links;
mod models;
mod pull;
mod residency;
pub mod schema;
pub mod target;
mod web;

pub use bench::{bench, BenchArgs, BenchPoint, BenchReport, BenchRun, Stat};
pub use chat::{chat, ChatArgs, ChatResult};
pub use doctor::{doctor, DoctorArgs, DoctorReport};
pub use embed::{embed, EmbedArgs, EmbedResult};
pub use gguf::{fit, info, FitArgs, FitResult, InfoArgs, InfoResult};
pub use hub::{files, search, FileRow, FilesArgs, FilesResult, SearchArgs};
pub use links::{links, Links, LinksArgs};
pub use models::{models, ModelsArgs};
pub use pull::{pull, Checksum, PullArgs, PullResult, PulledFile};
pub use residency::{load, pin, unload, unpin, LoadArgs, LoadResult, ModelArgs, PinResult, UnloadResult};
pub use web::{web_fetch, web_fetch_with, web_search, web_search_with, WebFetchArgs, WebSearchArgs};
pub use tokio_util::sync::CancellationToken;

use async_trait::async_trait;
use llmc_core::{Event, Fact};
use llmc_engine::Engine;
use llmc_hub::Hub;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use std::fmt;
use std::sync::Arc;
use tokio::sync::mpsc;

/// Was ein Befehl zum Laufen braucht. Billig zu klonen; Engine und Hub sind
/// geteilt, damit z. B. ein gestarteter `llama-server` zwischen Aufrufen erhalten
/// bleibt.
#[derive(Clone)]
pub struct Ctx {
    pub engine: Arc<Engine>,
    pub hub: Arc<Hub>,
    /// Bricht den laufenden Befehl ab. Fallenlassen der Future bricht ebenfalls ab.
    pub cancel: CancellationToken,
    /// Empfänger für Fortschritt und Ereignisse langer Befehle (optional).
    pub progress: Option<mpsc::UnboundedSender<Progress>>,
}

impl Ctx {
    pub fn new(engine: Arc<Engine>, hub: Arc<Hub>) -> Self {
        Self { engine, hub, cancel: CancellationToken::new(), progress: None }
    }

    pub fn with_defaults() -> Self {
        Self::new(Arc::new(Engine::with_defaults()), Arc::new(Hub::new()))
    }

    pub fn with_progress(mut self, tx: mpsc::UnboundedSender<Progress>) -> Self {
        self.progress = Some(tx);
        self
    }

    pub fn with_cancel(mut self, token: CancellationToken) -> Self {
        self.cancel = token;
        self
    }

    /// Meldet Fortschritt, falls jemand zuhört.
    pub fn report(&self, p: Progress) {
        if let Some(tx) = &self.progress {
            let _ = tx.send(p);
        }
    }
}

/// Fortschritt eines laufenden Befehls.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Progress {
    /// Ein Ereignis des Antwortstroms, unverändert.
    Chat { event: Event },
    /// Übertragene Bytes, z. B. beim Herunterladen.
    Bytes { done: u64, total: Fact<u64>, note: Option<String> },
    /// Stand einer Bench: Lauf `run` von `runs` bei Kontextlänge `context`
    /// (`run` 0 ist der Aufwärmlauf); `step` von `steps` über alle Läufe.
    Bench { context: u32, run: u32, runs: u32, step: u32, steps: u32, note: String },
}

/// Was ein Befehl bewirken kann. Grundlage für Freigaberegeln.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Effect {
    /// Liest nur lokal.
    Read,
    /// Liest aus dem Netz (z. B. Hugging Face), ändert nichts.
    Network,
    /// Ändert den Zustand der Backends (lädt z. B. ein Modell in den Speicher).
    Load,
    /// Schreibt oder löscht Dateien.
    Files,
}

/// Beschreibung eines Befehls.
#[derive(Debug, Clone, Serialize)]
pub struct Spec {
    pub id: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    /// JSON-Schema der Parameter (Objekt).
    pub params: Value,
    pub effect: Effect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// Parameter fehlen, sind falsch oder werden nicht unterstützt.
    InvalidArgs,
    /// Befehl oder Modell gibt es nicht.
    NotFound,
    /// Das Backend kann das nicht.
    Unsupported,
    Cancelled,
    Failed,
}

#[derive(Debug, Clone, Serialize)]
pub struct CmdError {
    pub kind: ErrorKind,
    pub message: String,
}

impl CmdError {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self { kind, message: message.into() }
    }
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidArgs, message)
    }
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::NotFound, message)
    }
    pub fn failed(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Failed, message)
    }
    pub fn cancelled() -> Self {
        Self::new(ErrorKind::Cancelled, "abgebrochen")
    }
}

impl fmt::Display for CmdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CmdError {}

#[async_trait]
pub trait Command: Send + Sync {
    fn spec(&self) -> Spec;
    async fn run(&self, ctx: &Ctx, args: Value) -> Result<Value, CmdError>;
}

/// Liest Parameter aus JSON; `null` gilt als leeres Objekt.
pub fn parse_args<T: DeserializeOwned>(args: Value) -> Result<T, CmdError> {
    let args = if args.is_null() { json!({}) } else { args };
    serde_json::from_value(args).map_err(|e| CmdError::invalid(format!("Parameter: {e}")))
}

pub fn to_value<T: Serialize>(v: &T) -> Result<Value, CmdError> {
    serde_json::to_value(v).map_err(|e| CmdError::failed(format!("Ergebnis nicht darstellbar: {e}")))
}

/// Verbindet eine typisierte Befehlsfunktion mit dem Register.
macro_rules! command {
    ($ty:ident, $id:literal, $title:literal, $desc:literal, $effect:expr, $params:expr, $f:path) => {
        pub(crate) struct $ty;

        #[async_trait::async_trait]
        impl $crate::Command for $ty {
            fn spec(&self) -> $crate::Spec {
                $crate::Spec { id: $id, title: $title, description: $desc, params: $params, effect: $effect }
            }

            async fn run(&self, ctx: &$crate::Ctx, args: serde_json::Value) -> Result<serde_json::Value, $crate::CmdError> {
                let args = $crate::parse_args(args)?;
                $crate::to_value(&$f(ctx, args).await?)
            }
        }
    };
}
pub(crate) use command;

/// Ein Schritt in [`Registry::batch`].
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Step {
    pub command: String,
    #[serde(default)]
    pub args: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchFailure {
    /// Index des fehlgeschlagenen Schritts (ab 0).
    pub index: usize,
    pub command: String,
    pub error: CmdError,
}

/// Ergebnis von [`Registry::batch`]: die Ergebnisse der erfolgreichen Schritte
/// und, falls einer fehlschlug, welcher. Danach läuft kein Schritt mehr.
/// Bereits ausgeführte Schritte werden nicht zurückgenommen.
#[derive(Debug, Clone, Serialize)]
pub struct BatchResult {
    pub results: Vec<Value>,
    pub failed: Option<BatchFailure>,
}

pub struct Registry {
    commands: Vec<Box<dyn Command>>,
}

impl Registry {
    pub fn empty() -> Self {
        Self { commands: Vec::new() }
    }

    /// Alle eingebauten Befehle.
    pub fn with_defaults() -> Self {
        let mut r = Self::empty();
        r.add(Box::new(links::Cmd));
        r.add(Box::new(doctor::Cmd));
        r.add(Box::new(models::Cmd));
        r.add(Box::new(embed::Cmd));
        r.add(Box::new(hub::SearchCmd));
        r.add(Box::new(hub::FilesCmd));
        r.add(Box::new(gguf::InfoCmd));
        r.add(Box::new(gguf::FitCmd));
        r.add(Box::new(pull::PullCmd));
        r.add(Box::new(chat::Cmd));
        r.add(Box::new(residency::LoadCmd));
        r.add(Box::new(residency::UnloadCmd));
        r.add(Box::new(residency::PinCmd));
        r.add(Box::new(residency::UnpinCmd));
        r.add(Box::new(bench::Cmd));
        r.add(Box::new(web::SearchCmd));
        r.add(Box::new(web::FetchCmd));
        r
    }

    /// Fügt einen Befehl hinzu. Eine doppelte ID ist ein Programmierfehler.
    pub fn add(&mut self, cmd: Box<dyn Command>) {
        let id = cmd.spec().id;
        assert!(self.get(id).is_none(), "Befehl {id} doppelt registriert");
        self.commands.push(cmd);
    }

    pub fn get(&self, id: &str) -> Option<&dyn Command> {
        self.commands.iter().find(|c| c.spec().id == id).map(|c| c.as_ref())
    }

    pub fn list(&self) -> Vec<Spec> {
        self.commands.iter().map(|c| c.spec()).collect()
    }

    /// Führt Befehl `id` aus. Bricht ab, sobald `ctx.cancel` ausgelöst wird.
    pub async fn run(&self, id: &str, args: Value, ctx: &Ctx) -> Result<Value, CmdError> {
        let Some(cmd) = self.get(id) else {
            let ids: Vec<&str> = self.commands.iter().map(|c| c.spec().id).collect();
            return Err(CmdError::not_found(format!("unbekannter Befehl {id:?}; vorhanden: {}", ids.join(", "))));
        };
        if ctx.cancel.is_cancelled() {
            return Err(CmdError::cancelled());
        }
        tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => Err(CmdError::cancelled()),
            r = cmd.run(ctx, args) => r,
        }
    }

    /// Führt Schritte nacheinander aus und hält beim ersten Fehler an.
    pub async fn batch(&self, steps: &[Step], ctx: &Ctx) -> BatchResult {
        let mut results = Vec::with_capacity(steps.len());
        for (index, step) in steps.iter().enumerate() {
            match self.run(&step.command, step.args.clone(), ctx).await {
                Ok(v) => results.push(v),
                Err(error) => {
                    return BatchResult {
                        results,
                        failed: Some(BatchFailure { index, command: step.command.clone(), error }),
                    }
                }
            }
        }
        BatchResult { results, failed: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> Ctx {
        Ctx::with_defaults()
    }

    #[test]
    fn ids_are_unique_and_schemas_are_objects() {
        let r = Registry::with_defaults();
        for s in r.list() {
            assert_eq!(s.params["type"], "object", "{}", s.id);
            assert_eq!(s.params["additionalProperties"], false, "{}", s.id);
        }
    }

    #[test]
    fn required_fields_are_declared_properties() {
        for s in Registry::with_defaults().list() {
            let props = s.params["properties"].as_object().unwrap();
            for r in s.params["required"].as_array().into_iter().flatten() {
                assert!(props.contains_key(r.as_str().unwrap()), "{}: {r}", s.id);
            }
        }
    }

    #[test]
    fn new_commands_are_registered_with_their_effect() {
        let r = Registry::with_defaults();
        let effect = |id: &str| r.get(id).unwrap_or_else(|| panic!("{id} fehlt")).spec().effect;
        assert_eq!(effect("hub.files"), Effect::Network);
        assert_eq!(effect("models.info"), Effect::Network);
        assert_eq!(effect("models.fit"), Effect::Network);
        assert_eq!(effect("models.pull"), Effect::Files);
        let fit = r.get("models.fit").unwrap().spec().params;
        assert_eq!(fit["properties"]["kv"]["enum"], json!(["f16", "q8_0", "q4_0"]));
        assert_eq!(fit["required"], json!(["target"]));
    }

    #[tokio::test]
    async fn missing_required_parameter_is_rejected() {
        for id in ["hub.files", "models.info", "models.fit", "models.pull"] {
            let e = Registry::with_defaults().run(id, json!({}), &ctx()).await.unwrap_err();
            assert_eq!(e.kind, ErrorKind::InvalidArgs, "{id}");
        }
    }

    #[tokio::test]
    async fn unknown_command_is_not_found() {
        let e = Registry::with_defaults().run("gibt.es.nicht", Value::Null, &ctx()).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::NotFound);
    }

    #[tokio::test]
    async fn unknown_parameter_is_rejected() {
        let e = Registry::with_defaults().run("app.links", json!({"x": 1}), &ctx()).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::InvalidArgs);
    }

    #[tokio::test]
    async fn batch_stops_at_first_failure() {
        let steps = vec![
            Step { command: "app.links".into(), args: Value::Null },
            Step { command: "nope".into(), args: Value::Null },
            Step { command: "app.links".into(), args: Value::Null },
        ];
        let r = Registry::with_defaults().batch(&steps, &ctx()).await;
        assert_eq!(r.results.len(), 1);
        assert_eq!(r.failed.unwrap().index, 1);
    }

    #[tokio::test]
    async fn bench_rejects_zero_context_before_loading() {
        let e = Registry::with_defaults()
            .run("bench.run", json!({"model": "gibt-es-nicht", "contexts": [0]}), &ctx())
            .await
            .unwrap_err();
        assert_eq!(e.kind, ErrorKind::InvalidArgs);
    }

    #[tokio::test]
    async fn cancelled_context_runs_nothing() {
        let c = ctx();
        c.cancel.cancel();
        let e = Registry::with_defaults().run("app.links", Value::Null, &c).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::Cancelled);
    }
}
