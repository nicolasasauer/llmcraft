//! LLM Craft's command registry.
//!
//! The guiding rule, as in DeckCraft: *every action is a command.* The command
//! line, the desktop app and the MCP server use the same registry, so whatever
//! a person can do, an agent can do too, and the other way round.
//!
//! Each command exists twice:
//! * as a typed function (`doctor(&ctx, DoctorArgs)` → [`DoctorReport`]) for Rust
//!   callers, without a detour through JSON,
//! * as an entry in the [`Registry`] (`run("app.doctor", json, &ctx)`) for the
//!   command line's JSON, MCP and scripts. The entry calls the typed function.
//!
//! Commands never write to stdout. Long commands report progress through
//! [`Ctx::progress`] and can be cancelled through [`Ctx::cancel`] or by dropping
//! the future. Uncertain values travel as [`llmc_core::Fact`].
//!
//! Command titles, descriptions and errors are English: they are read by agents
//! and are the source text for translation.

mod chat;
pub mod chats;
mod doctor;
pub mod fit;
mod hub;
mod links;
mod models;
pub mod plan;
pub mod schema;
pub mod secrets;
pub mod settings;
pub mod starter;

pub use chat::{ChatArgs, ChatResult, NEW_CHAT, chat};
pub use chats::{Chat, ChatIdArgs, ChatStore, ChatSummary, ChatsListArgs, MessageState, StoredMessage, chats_delete, chats_get, chats_list};
pub use doctor::{DoctorArgs, DoctorReport, doctor};
pub use fit::{Compute, FitArgs, FitResult, HwSnapshot, InfoReport, TargetArgs, fit, info};
pub use hub::{FileRow, FilesArgs, PullArgs, PullPlan, PullResult, RepoFiles, SearchArgs, files, pull, pull_plan, pull_planned, search};
pub use links::{Links, LinksArgs, links};
pub use models::{ModelsArgs, models};
pub use plan::{LoadPlan, OptimizeArgs, Optimized, PlanArgs, PlanNote, optimize, plan};
pub use settings::{Prefs, SettingsHandle, SettingsReport, SettingsSetArgs, Think, settings_get, settings_set};
pub use starter::{Starter, StarterClass, StarterEntry, Starters, StartersArgs, starters};
pub use tokio_util::sync::CancellationToken;

use async_trait::async_trait;
use llmc_core::{Event, Fact};
use llmc_engine::Engine;
use llmc_hub::Hub;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::mpsc;

/// Which files a caller may touch. The MCP server installs one built from its
/// `--automation-read-root` and `--automation-write-root`; without a policy
/// (the command line, the desktop app) every path is allowed.
pub trait PathPolicy: Send + Sync {
    /// `path` resolved, when it may be read; otherwise why not.
    fn read(&self, path: &Path) -> Result<PathBuf, String>;
    /// `path` resolved, when it may be written; otherwise why not.
    fn write(&self, path: &Path) -> Result<PathBuf, String>;
}

/// What a command needs to run. Cheap to clone; engine, hub, settings and chat
/// store are shared, so a loaded model survives between calls.
#[derive(Clone)]
pub struct Ctx {
    pub engine: Arc<Engine>,
    pub hub: Arc<Hub>,
    pub settings: SettingsHandle,
    pub chats: Arc<ChatStore>,
    /// Confines file access; `None` allows every path.
    pub policy: Option<Arc<dyn PathPolicy>>,
    /// Cancels the running command. Dropping the future cancels too.
    pub cancel: CancellationToken,
    /// Receives progress and events of long commands (optional).
    pub progress: Option<mpsc::UnboundedSender<Progress>>,
}

impl Ctx {
    pub fn new(engine: Arc<Engine>, hub: Arc<Hub>, settings: SettingsHandle, chats: Arc<ChatStore>) -> Self {
        Self { engine, hub, settings, chats, policy: None, cancel: CancellationToken::new(), progress: None }
    }

    /// The context every front end starts from: the user's settings (which set
    /// the model folder), the Hugging Face token from the environment or the
    /// keychain, the default backends and the chat store.
    pub fn with_defaults() -> Self {
        let settings = SettingsHandle::open();
        let hub = Hub::with_token(secrets::hf_token());
        let chats = ChatStore::open(llmc_core::paths::chats_dir());
        Self::new(Arc::new(Engine::with_defaults()), Arc::new(hub), settings, Arc::new(chats))
    }

    pub fn with_progress(mut self, tx: mpsc::UnboundedSender<Progress>) -> Self {
        self.progress = Some(tx);
        self
    }

    pub fn with_cancel(mut self, token: CancellationToken) -> Self {
        self.cancel = token;
        self
    }

    pub fn with_policy(mut self, policy: Arc<dyn PathPolicy>) -> Self {
        self.policy = Some(policy);
        self
    }

    /// Reports progress, if anyone listens.
    pub fn report(&self, p: Progress) {
        if let Some(tx) = &self.progress {
            let _ = tx.send(p);
        }
    }

    /// `path` as it may be read under the policy.
    pub fn readable(&self, path: &Path) -> Result<PathBuf, CmdError> {
        match &self.policy {
            Some(p) => p.read(path).map_err(|e| CmdError::new(ErrorKind::Denied, e)),
            None => Ok(path.to_path_buf()),
        }
    }

    /// `path` as it may be written under the policy.
    pub fn writable(&self, path: &Path) -> Result<PathBuf, CmdError> {
        match &self.policy {
            Some(p) => p.write(path).map_err(|e| CmdError::new(ErrorKind::Denied, e)),
            None => Ok(path.to_path_buf()),
        }
    }
}

/// Progress of a running command.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Progress {
    /// An event of the answer stream, unchanged.
    Chat { event: Event },
    /// The stored chat an answer goes to; sent once the question is saved, before the model runs.
    Stored { chat: String },
    /// Bytes transferred, e.g. while downloading.
    Bytes { done: u64, total: Fact<u64>, note: Option<String> },
}

/// What a command can do. The basis for approval rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Effect {
    /// Reads local state only.
    Read,
    /// Reads from the network (e.g. Hugging Face), changes nothing.
    Network,
    /// Changes the state of the backends (e.g. loads a model into memory).
    Load,
    /// Writes or deletes files.
    Files,
}

/// A command's description.
#[derive(Debug, Clone, Serialize)]
pub struct Spec {
    pub id: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    /// JSON schema of the parameters (an object).
    pub params: Value,
    pub effect: Effect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// Parameters are missing, wrong or not supported.
    InvalidArgs,
    /// There is no such command, model or chat.
    NotFound,
    /// The backend, or this machine, cannot do that.
    Unsupported,
    /// The path lies outside the folders the caller may use.
    Denied,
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
        Self::new(ErrorKind::Cancelled, "cancelled")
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

/// Reads parameters from JSON; `null` counts as an empty object.
pub fn parse_args<T: DeserializeOwned>(args: Value) -> Result<T, CmdError> {
    let args = if args.is_null() { json!({}) } else { args };
    serde_json::from_value(args).map_err(|e| CmdError::invalid(format!("parameters: {e}")))
}

pub fn to_value<T: Serialize>(v: &T) -> Result<Value, CmdError> {
    serde_json::to_value(v).map_err(|e| CmdError::failed(format!("the result cannot be serialized: {e}")))
}

/// Connects a typed command function to the registry.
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

/// One step of [`Registry::batch`].
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Step {
    pub command: String,
    #[serde(default)]
    pub args: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchFailure {
    /// Index of the failed step (from 0).
    pub index: usize,
    pub command: String,
    pub error: CmdError,
}

/// Result of [`Registry::batch`]: the results of the steps that succeeded and,
/// if one failed, which. No step runs after it. Steps that already ran are not
/// undone.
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

    /// Every built-in command.
    pub fn with_defaults() -> Self {
        let mut r = Self::empty();
        let all: [Box<dyn Command>; 19] = [
            Box::new(links::Cmd),
            Box::new(doctor::Cmd),
            Box::new(settings::GetCmd),
            Box::new(settings::SetCmd),
            Box::new(models::Cmd),
            Box::new(fit::InfoCmd),
            Box::new(fit::FitCmd),
            Box::new(plan::PlanCmd),
            Box::new(plan::OptimizeCmd),
            Box::new(starter::Cmd),
            Box::new(hub::SearchCmd),
            Box::new(hub::FilesCmd),
            Box::new(hub::PullCmd),
            Box::new(secrets::StatusCmd),
            Box::new(secrets::ClearCmd),
            Box::new(chat::Cmd),
            Box::new(chats::ListCmd),
            Box::new(chats::GetCmd),
            Box::new(chats::DeleteCmd),
        ];
        for cmd in all {
            r.add(cmd);
        }
        r
    }

    /// Adds a command. A command whose id is taken replaces the earlier one, so
    /// an id always names exactly one command.
    pub fn add(&mut self, cmd: Box<dyn Command>) {
        let id = cmd.spec().id;
        self.commands.retain(|c| c.spec().id != id);
        self.commands.push(cmd);
    }

    pub fn get(&self, id: &str) -> Option<&dyn Command> {
        self.commands.iter().find(|c| c.spec().id == id).map(|c| c.as_ref())
    }

    pub fn list(&self) -> Vec<Spec> {
        self.commands.iter().map(|c| c.spec()).collect()
    }

    /// Runs command `id`. Stops as soon as `ctx.cancel` fires.
    pub async fn run(&self, id: &str, args: Value, ctx: &Ctx) -> Result<Value, CmdError> {
        let Some(cmd) = self.get(id) else {
            let ids: Vec<&str> = self.commands.iter().map(|c| c.spec().id).collect();
            return Err(CmdError::not_found(format!("unknown command {id:?}; there are: {}", ids.join(", "))));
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

    /// Runs steps one after the other and stops at the first failure.
    pub async fn batch(&self, steps: &[Step], ctx: &Ctx) -> BatchResult {
        let mut results = Vec::with_capacity(steps.len());
        for (index, step) in steps.iter().enumerate() {
            match self.run(&step.command, step.args.clone(), ctx).await {
                Ok(v) => results.push(v),
                Err(error) => {
                    return BatchResult { results, failed: Some(BatchFailure { index, command: step.command.clone(), error }) };
                }
            }
        }
        BatchResult { results, failed: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A context that touches neither the user's settings nor their chats.
    fn ctx() -> Ctx {
        let chats = ChatStore::open(std::env::temp_dir().join("llmcraft-test-chats-unused"));
        Ctx::new(Arc::new(Engine::with_defaults()), Arc::new(Hub::with_token(None)), SettingsHandle::in_memory(), Arc::new(chats))
    }

    #[test]
    fn ids_are_unique_and_schemas_are_objects() {
        let r = Registry::with_defaults();
        let mut ids: Vec<&str> = r.list().iter().map(|s| s.id).collect();
        let registered = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), registered, "an id is registered twice");
        for s in r.list() {
            assert_eq!(s.params["type"], "object", "{}", s.id);
            assert_eq!(s.params["additionalProperties"], false, "{}", s.id);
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

    struct Nowhere;

    impl PathPolicy for Nowhere {
        fn read(&self, path: &Path) -> Result<PathBuf, String> {
            Err(format!("{} is outside the read roots", path.display()))
        }
        fn write(&self, path: &Path) -> Result<PathBuf, String> {
            Err(format!("{} is outside the write roots", path.display()))
        }
    }

    #[tokio::test]
    async fn a_policy_denies_paths_before_anything_is_touched() {
        let c = ctx().with_policy(Arc::new(Nowhere));
        let r = Registry::with_defaults();
        let file = std::env::temp_dir().join("llmcraft-test-policy.gguf");
        std::fs::write(&file, b"GGUF").unwrap();
        let e = r.run("model.info", json!({"target": file}), &c).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::Denied);
        let e = r.run("chats.delete", json!({"id": "abc"}), &c).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::Denied);
        let e = r.run("settings.set", json!({"models_dir": std::env::temp_dir()}), &c).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::Denied);
        let _ = std::fs::remove_file(file);
    }

    #[tokio::test]
    async fn cancelled_context_runs_nothing() {
        let c = ctx();
        c.cancel.cancel();
        let e = Registry::with_defaults().run("app.links", Value::Null, &c).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::Cancelled);
    }
}
