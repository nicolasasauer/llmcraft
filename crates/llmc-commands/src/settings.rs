//! Settings in `config.toml`, stored with `craft-settings` like every Craft app:
//! the platform config folder, atomic saves, a backup and recovery of damaged files.
//!
//! `settings.get` and `settings.set` are the commands; the desktop app holds the
//! same [`SettingsHandle`] and saves through [`SettingsHandle::tick`].

use crate::{CmdError, Ctx, Effect, command, schema};
use craft_settings::{DocumentMut, Location, MigrateError, Settings, SettingsStore};
use llmc_core::{GpuMode, paths};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Whether a model should show its reasoning.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Think {
    /// Up to the model.
    #[default]
    Auto,
    On,
    Off,
}

impl Think {
    pub fn as_option(self) -> Option<bool> {
        match self {
            Think::Auto => None,
            Think::On => Some(true),
            Think::Off => Some(false),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct General {
    /// Interface language: `auto` follows the system, otherwise a code such as `de`.
    pub language: String,
}

impl Default for General {
    fn default() -> Self {
        General { language: "auto".into() }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Models {
    /// Where models are downloaded to. Empty: the suite's shared model folder.
    pub dir: String,
}

/// What the chat inspector remembers between sessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ChatPrefs {
    /// The model chosen last, as `backend/id`.
    pub model: String,
    pub system_prompt: String,
    pub temperature: f64,
    /// Context length in tokens; 0 leaves it to the backend.
    pub context_length: u32,
    pub gpu: GpuMode,
    pub think: Think,
}

impl Default for ChatPrefs {
    fn default() -> Self {
        ChatPrefs { model: String::new(), system_prompt: String::new(), temperature: 0.7, context_length: 0, gpu: GpuMode::Auto, think: Think::Auto }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Prefs {
    pub general: General,
    pub models: Models,
    pub chat: ChatPrefs,
}

impl Settings for Prefs {
    const APP_ID: &'static str = "llmcraft";
    const SCHEMA_VERSION: u32 = 1;

    fn migrate(_from: u32, _doc: &mut DocumentMut) -> Result<(), MigrateError> {
        Ok(())
    }
}

/// The settings store, shared between commands and the desktop app.
#[derive(Clone)]
pub struct SettingsHandle {
    store: Arc<Mutex<SettingsStore<Prefs>>>,
    /// What went wrong while loading, for the app to show.
    problems: Arc<Vec<String>>,
}

impl SettingsHandle {
    /// Opens the settings. Never fails: a damaged file is moved aside and reported.
    ///
    /// With `LLMCRAFT_HOME` set (and no `LLMCRAFT_CONFIG_DIR`) the file lives in
    /// `<home>/config`, so tests and agents never touch the user's own settings.
    pub fn open() -> Self {
        let location = match (std::env::var_os("LLMCRAFT_CONFIG_DIR"), paths::isolated_home()) {
            (None, Some(home)) => Location::Dir(home.join("config")),
            _ => Location::Auto,
        };
        Self::open_in(location)
    }

    /// Settings that live in memory only.
    pub fn in_memory() -> Self {
        Self::open_in(Location::Memory)
    }

    fn open_in(location: Location) -> Self {
        let (store, report) = SettingsStore::<Prefs>::open(location);
        let mut problems = Vec::new();
        if let Some(moved) = &report.broken_moved_to {
            problems.push(format!("The settings file was damaged and has been moved to {}", moved.display()));
        }
        for e in &report.section_errors {
            problems.push(format!("Settings section [{}] was reset: {}", e.section, e.message));
        }
        let handle = SettingsHandle { store: Arc::new(Mutex::new(store)), problems: Arc::new(problems) };
        handle.apply();
        handle
    }

    fn lock(&self) -> MutexGuard<'_, SettingsStore<Prefs>> {
        self.store.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Makes the settings other crates read through `llmc_core::paths` take effect.
    fn apply(&self) {
        let dir = self.lock().get().models.dir.trim().to_string();
        paths::set_models_dir((!dir.is_empty()).then(|| PathBuf::from(dir)));
    }

    pub fn get(&self) -> Prefs {
        self.lock().get().clone()
    }

    /// Changes the settings; they are saved by the next [`tick`](Self::tick) or [`flush`](Self::flush).
    pub fn update(&self, f: impl FnOnce(&mut Prefs)) {
        self.lock().update(f);
        self.apply();
    }

    /// Saves pending changes once they have settled. Returns when to call again, if a save is pending.
    pub fn tick(&self) -> Option<web_time::Instant> {
        self.lock().tick(web_time::Instant::now()).next_deadline
    }

    /// Saves now.
    pub fn flush(&self) -> Result<(), String> {
        self.lock().flush().map_err(|e| e.to_string())
    }

    /// The settings file, unless the settings are kept in memory.
    pub fn path(&self) -> Option<PathBuf> {
        self.lock().path().map(PathBuf::from)
    }

    pub fn problems(&self) -> &[String] {
        &self.problems
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SettingsGetArgs {}

#[derive(Debug, Clone, Serialize)]
pub struct SettingsReport {
    /// The settings file; `null` when settings are kept in memory.
    pub file: Option<String>,
    /// The folder models are downloaded to, with every override applied.
    pub models_dir: String,
    pub settings: Prefs,
    pub problems: Vec<String>,
}

fn report(ctx: &Ctx) -> SettingsReport {
    SettingsReport {
        file: ctx.settings.path().map(|p| p.display().to_string()),
        models_dir: paths::models_dir().display().to_string(),
        settings: ctx.settings.get(),
        problems: ctx.settings.problems().to_vec(),
    }
}

pub async fn settings_get(ctx: &Ctx, _args: SettingsGetArgs) -> Result<SettingsReport, CmdError> {
    Ok(report(ctx))
}

/// Every field is optional; only the given ones change.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SettingsSetArgs {
    #[serde(default)]
    pub language: Option<String>,
    /// Empty string: back to the suite's shared model folder.
    #[serde(default)]
    pub models_dir: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub context_length: Option<u32>,
    #[serde(default)]
    pub gpu: Option<GpuMode>,
    #[serde(default)]
    pub think: Option<Think>,
}

pub async fn settings_set(ctx: &Ctx, args: SettingsSetArgs) -> Result<SettingsReport, CmdError> {
    if let Some(t) = args.temperature
        && !(0.0..=2.0).contains(&t)
    {
        return Err(CmdError::invalid("temperature must be between 0 and 2"));
    }
    if let Some(c) = args.context_length
        && c != 0
        && !(256..=1_048_576).contains(&c)
    {
        return Err(CmdError::invalid("context_length must be 0 or between 256 and 1048576"));
    }
    if let Some(l) = &args.language
        && (l.is_empty() || l.len() > 16 || !l.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'))
    {
        return Err(CmdError::invalid("language must be `auto` or a language code such as `de`"));
    }
    if let Some(dir) = args.models_dir.as_deref().map(str::trim).filter(|d| !d.is_empty()) {
        let dir = PathBuf::from(dir);
        if !dir.is_absolute() {
            return Err(CmdError::invalid("models_dir must be an absolute path"));
        }
        ctx.writable(&dir)?;
    }
    if let Some(file) = ctx.settings.path() {
        ctx.writable(&file)?;
    }
    ctx.settings.update(|p| {
        if let Some(v) = args.language {
            p.general.language = v;
        }
        if let Some(v) = args.models_dir {
            p.models.dir = v.trim().to_string();
        }
        if let Some(v) = args.model {
            p.chat.model = v;
        }
        if let Some(v) = args.system_prompt {
            p.chat.system_prompt = v;
        }
        if let Some(v) = args.temperature {
            p.chat.temperature = v;
        }
        if let Some(v) = args.context_length {
            p.chat.context_length = v;
        }
        if let Some(v) = args.gpu {
            p.chat.gpu = v;
        }
        if let Some(v) = args.think {
            p.chat.think = v;
        }
    });
    ctx.settings.flush().map_err(|e| CmdError::failed(format!("settings could not be saved: {e}")))?;
    Ok(report(ctx))
}

command!(
    GetCmd,
    "settings.get",
    "Settings",
    "The settings, the file they are stored in and the folder models are downloaded to.",
    Effect::Read,
    schema::object(json!({}), &[]),
    settings_get
);

command!(
    SetCmd,
    "settings.set",
    "Change settings",
    "Changes the given settings and saves them. Fields left out keep their value.",
    Effect::Files,
    schema::object(
        json!({
            "language": schema::string("Interface language: auto, or a code such as de"),
            "models_dir": schema::string("Absolute folder for downloaded models; empty for the suite's shared model folder"),
            "model": schema::string("Default chat model, as backend/id"),
            "system_prompt": schema::string("Default system prompt"),
            "temperature": schema::number("Default temperature", 0.0, 2.0),
            "context_length": schema::integer("Default context length in tokens; 0 leaves it to the backend", 0, 1_048_576),
            "gpu": schema::one_of("How much of the model goes to the GPU", &["auto", "max", "off"]),
            "think": schema::one_of("Whether models show their reasoning", &["auto", "on", "off"]),
        }),
        &[]
    ),
    settings_set
);
