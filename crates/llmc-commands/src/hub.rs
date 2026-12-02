//! Befehle rund um Hugging Face. `files`, `info`, `fit` und `pull` folgen,
//! sobald die Hilfsfunktionen dafür in `llmc-hub` liegen.

use crate::{command, schema, CmdError, Ctx, Effect};
use llmc_hub::RepoHit;
use serde::Deserialize;
use serde_json::json;

fn default_limit() -> u32 {
    15
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchArgs {
    pub query: String,
    #[serde(default = "default_limit")]
    pub limit: u32,
}

pub async fn search(ctx: &Ctx, args: SearchArgs) -> Result<Vec<RepoHit>, CmdError> {
    if args.query.trim().is_empty() {
        return Err(CmdError::invalid("query ist leer"));
    }
    if !(1..=100).contains(&args.limit) {
        return Err(CmdError::invalid("limit muss zwischen 1 und 100 liegen"));
    }
    ctx.hub.search(&args.query, args.limit).await.map_err(|e| CmdError::failed(e.to_string()))
}

command!(
    SearchCmd,
    "hub.search",
    "Hugging Face durchsuchen",
    "Sucht GGUF-Modelle auf Hugging Face (nach Downloads sortiert).",
    Effect::Network,
    schema::object(
        json!({
            "query": schema::string("Suchtext, z. B. qwen2.5 7b instruct"),
            "limit": schema::integer("Höchstzahl der Treffer (Vorgabe 15)", 1, 100),
        }),
        &["query"]
    ),
    search
);
