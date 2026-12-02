//! `models.list`: the models of every backend in one list.

use crate::{CmdError, Ctx, Effect, command, schema};
use llmc_engine::ListResult;
use serde::Deserialize;
use serde_json::json;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelsArgs {
    /// Only this backend.
    #[serde(default)]
    pub backend: Option<String>,
}

pub async fn models(ctx: &Ctx, args: ModelsArgs) -> Result<ListResult, CmdError> {
    if let Some(b) = &args.backend
        && !ctx.engine.backends().any(|x| x.id() == b)
    {
        {
            let ids: Vec<&str> = ctx.engine.backends().map(|x| x.id()).collect();
            return Err(CmdError::invalid(format!("unknown backend {b:?}; there are: {}", ids.join(", "))));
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
    "Models",
    "The models of every backend with size, quantization, context length and state. A value that is missing comes as a Fact with the reason. A backend that cannot be reached is listed under errors.",
    Effect::Read,
    schema::object(json!({"backend": schema::one_of("Only this backend", &["llmcraft", "llamacpp", "ollama", "lmstudio"])}), &[]),
    models
);
