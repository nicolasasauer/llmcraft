//! `app.links`: where to turn (like `app.links` in DeckCraft).

use crate::{CmdError, Ctx, Effect, command, schema};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinksArgs {}

#[derive(Debug, Clone, Serialize)]
pub struct Links {
    /// LLM Craft's source code.
    pub source: &'static str,
    /// The ArtCraft suite LLM Craft is built for.
    pub suite: &'static str,
    /// The suite's community.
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
    "LLM Craft's source code and the links of the ArtCraft suite.",
    Effect::Read,
    schema::object(json!({}), &[]),
    links
);
