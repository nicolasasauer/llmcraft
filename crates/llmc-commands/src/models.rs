//! `models.list`: alle Modelle aller Backends in einer Liste.

use crate::{command, schema, CmdError, Ctx, Effect};
use llmc_engine::ListResult;
use serde::Deserialize;
use serde_json::json;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelsArgs {
    /// Nur dieses Backend.
    #[serde(default)]
    pub backend: Option<String>,
}

pub async fn models(ctx: &Ctx, args: ModelsArgs) -> Result<ListResult, CmdError> {
    if let Some(b) = &args.backend {
        if !ctx.engine.backends().any(|x| x.id() == b) {
            let ids: Vec<&str> = ctx.engine.backends().map(|x| x.id()).collect();
            return Err(CmdError::invalid(format!("unbekanntes Backend {b:?}; vorhanden: {}", ids.join(", "))));
        }
    }
    let mut list = ctx.engine.list().await;
    if let Some(b) = &args.backend {
        list.models.retain(|m| m.backend == b);
        list.errors.retain(|(id, _)| id == b);
    }
    Ok(list)
}

command!(
    Cmd,
    "models.list",
    "Modelle",
    "Alle Modelle aller Backends mit Größe, Quantisierung, Kontextlänge und Zustand. Fehlende Angaben kommen als Fact mit Grund. Ein nicht erreichbares Backend steht unter errors.",
    Effect::Read,
    schema::object(json!({"backend": schema::one_of("Nur dieses Backend", &["llmcraft", "llamacpp", "ollama", "lmstudio"])}), &[]),
    models
);
