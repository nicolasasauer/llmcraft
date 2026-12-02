//! Welche Modelle im Speicher bleiben: `models.load` (Vorwärmen),
//! `models.unload`, `models.pin` und `models.unpin`.
//!
//! Wirkt nur, solange der Prozess läuft, der die Engine hält (Desktop-App,
//! `serve`, MCP-Server): Die eigene Engine rechnet im selben Prozess.

use crate::{command, schema, CmdError, Ctx, Effect, ErrorKind};
use llmc_core::{GpuMode, LoadOptions, MAX_KEEP_ALIVE_SECS};
use llmc_engine::{LoadReport, ModelEntry};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoadArgs {
    /// `backend/id` oder ein eindeutiger Name.
    pub model: String,
    #[serde(default)]
    pub context_length: Option<u32>,
    #[serde(default)]
    pub gpu: GpuMode,
    /// Haltedauer in Sekunden nach der letzten Anfrage.
    #[serde(default)]
    pub keep_alive: Option<u32>,
    /// Zusätzlich anheften.
    #[serde(default)]
    pub pin: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoadResult {
    /// Aufgelöster Name, `backend/id`.
    pub model: String,
    #[serde(flatten)]
    pub report: LoadReport,
    /// Der Eintrag nach dem Laden (Zustand, Restlaufzeit, angeheftet).
    pub entry: Option<ModelEntry>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelArgs {
    pub model: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct UnloadResult {
    pub model: String,
    /// `false`, wenn das Modell gar nicht geladen war.
    pub unloaded: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct PinResult {
    pub model: String,
    pub pinned: bool,
}

fn unsupported(e: String) -> CmdError {
    CmdError::new(ErrorKind::Unsupported, e)
}

/// Lädt ein Modell vor, ohne zu antworten.
pub async fn load(ctx: &Ctx, args: LoadArgs) -> Result<LoadResult, CmdError> {
    let opts = LoadOptions { context_length: args.context_length, gpu: args.gpu, keep_alive: args.keep_alive };
    opts.check().map_err(CmdError::invalid)?;
    if args.keep_alive == Some(0) && !args.pin {
        return Err(CmdError::invalid("keep_alive 0 würde das Modell sofort wieder entladen"));
    }
    let model = ctx.engine.resolve(&args.model).await.map_err(CmdError::not_found)?;
    let report = ctx.engine.load(&model, &opts, args.pin).await.map_err(unsupported)?;
    let entry = ctx.engine.resolve(&model.full_name()).await.ok();
    Ok(LoadResult { model: model.full_name(), report, entry })
}

pub async fn unload(ctx: &Ctx, args: ModelArgs) -> Result<UnloadResult, CmdError> {
    let model = ctx.engine.resolve(&args.model).await.map_err(CmdError::not_found)?;
    let unloaded = ctx.engine.unload(&model).await.map_err(unsupported)?;
    Ok(UnloadResult { model: model.full_name(), unloaded })
}

pub async fn pin(ctx: &Ctx, args: ModelArgs) -> Result<PinResult, CmdError> {
    set_pinned(ctx, args, true).await
}

pub async fn unpin(ctx: &Ctx, args: ModelArgs) -> Result<PinResult, CmdError> {
    set_pinned(ctx, args, false).await
}

async fn set_pinned(ctx: &Ctx, args: ModelArgs, pinned: bool) -> Result<PinResult, CmdError> {
    let model = ctx.engine.resolve(&args.model).await.map_err(CmdError::not_found)?;
    ctx.engine.set_pinned(&model, pinned).await.map_err(unsupported)?;
    Ok(PinResult { model: model.full_name(), pinned })
}

fn model_only() -> serde_json::Value {
    schema::object(json!({"model": schema::string("backend/id oder eindeutiger Name, siehe models.list")}), &["model"])
}

command!(
    LoadCmd,
    "models.load",
    "Modell vorwärmen",
    "Lädt ein Modell in den Speicher, ohne zu antworten, damit die erste Frage nicht warten muss. keep_alive (Sekunden, höchstens ein Tag) legt fest, wie lange es nach der letzten Anfrage geladen bleibt; pin: true heftet es an (wird nie verdrängt und läuft nicht ab). Ist kein Platz, entlädt die eigene Engine das am längsten unbenutzte, nicht angeheftete Modell.",
    Effect::Load,
    schema::object(
        json!({
            "model": schema::string("backend/id oder eindeutiger Name, siehe models.list"),
            "context_length": schema::integer("Kontextlänge in Tokens", 256, 1_048_576),
            "gpu": schema::one_of("GPU-Anteil", &["auto", "max", "off"]),
            "keep_alive": schema::integer("Haltedauer in Sekunden nach der letzten Anfrage", 0, MAX_KEEP_ALIVE_SECS as u64),
            "pin": schema::boolean("zusätzlich anheften"),
        }),
        &["model"]
    ),
    load
);

command!(
    UnloadCmd,
    "models.unload",
    "Modell entladen",
    "Gibt den Speicher eines geladenen Modells frei, auch wenn es angeheftet ist. Rechnet es gerade, wird mit Grund abgelehnt. unloaded: false heißt, es war nicht geladen.",
    Effect::Load,
    model_only(),
    unload
);

command!(
    PinCmd,
    "models.pin",
    "Modell anheften",
    "Heftet ein geladenes Modell an: Es wird nicht verdrängt und läuft nicht ab, bis models.unpin oder models.unload. Nicht geladene Modelle erst mit models.load laden.",
    Effect::Load,
    model_only(),
    pin
);

command!(
    UnpinCmd,
    "models.unpin",
    "Modell lösen",
    "Löst ein angeheftetes Modell. Danach gilt wieder seine Haltedauer (keep_alive), gezählt ab jetzt.",
    Effect::Load,
    model_only(),
    unpin
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Registry;

    #[tokio::test]
    async fn rejects_out_of_range_keep_alive() {
        let ctx = Ctx::with_defaults();
        let e = Registry::with_defaults()
            .run("models.load", json!({"model": "x", "keep_alive": MAX_KEEP_ALIVE_SECS + 1}), &ctx)
            .await
            .unwrap_err();
        assert_eq!(e.kind, ErrorKind::InvalidArgs);
        let e = Registry::with_defaults().run("models.load", json!({"model": "x", "keep_alive": 0}), &ctx).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::InvalidArgs);
    }

    #[test]
    fn commands_are_registered() {
        let r = Registry::with_defaults();
        for id in ["models.load", "models.unload", "models.pin", "models.unpin"] {
            assert!(r.get(id).is_some(), "{id}");
        }
    }
}
