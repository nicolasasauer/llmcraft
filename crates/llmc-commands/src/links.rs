//! `app.links`: wohin man sich wenden kann (wie `app.links` in DeckCraft).

use crate::{command, schema, CmdError, Ctx, Effect};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinksArgs {}

#[derive(Debug, Clone, Serialize)]
pub struct Links {
    /// Quellcode von LLM Craft.
    pub source: &'static str,
    /// Die ArtCraft-Suite, zu der LLM Craft gehören soll.
    pub suite: &'static str,
    /// Community der Suite.
    pub suite_community: &'static str,
}

pub async fn links(_ctx: &Ctx, _args: LinksArgs) -> Result<Links, CmdError> {
    Ok(Links {
        source: env!("CARGO_PKG_REPOSITORY"),
        suite: "https://getartcraft.com",
        suite_community: "https://discord.gg/artcraft",
    })
}

command!(
    Cmd,
    "app.links",
    "Links",
    "Quellcode von LLM Craft und Links der ArtCraft-Suite.",
    Effect::Read,
    schema::object(json!({}), &[]),
    links
);
