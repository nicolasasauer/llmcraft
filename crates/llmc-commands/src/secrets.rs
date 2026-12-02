//! The Hugging Face token. It comes from the `HF_TOKEN` environment variable or
//! from the operating system's keychain, never from a settings file.

use crate::{CmdError, Ctx, Effect, ErrorKind, command, schema};
use llmc_core::paths;
use serde::{Deserialize, Serialize};
use serde_json::json;

const SERVICE: &str = "ArtCraft LLM Craft";
const ACCOUNT: &str = "huggingface-token";

fn entry() -> Result<keyring_core::Entry, String> {
    // With LLMCRAFT_HOME set, tests and agents stay away from the user's keychain.
    if paths::isolated_home().is_some() {
        return Err("the keychain is not used while LLMCRAFT_HOME is set".into());
    }
    // Installs the platform store on the first call, once per process.
    keyring::Entry::store_status().as_ref().map_err(|e| e.to_string())?;
    #[cfg(target_os = "windows")]
    {
        // Local: a token for this machine should not roam with the profile.
        let modifiers = std::collections::HashMap::from([("persistence", "Local")]);
        keyring_core::Entry::new_with_modifiers(SERVICE, ACCOUNT, &modifiers).map_err(|e| e.to_string())
    }
    #[cfg(not(target_os = "windows"))]
    keyring_core::Entry::new(SERVICE, ACCOUNT).map_err(|e| e.to_string())
}

fn from_env() -> Option<String> {
    std::env::var("HF_TOKEN").ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty())
}

fn from_keychain() -> Result<Option<String>, String> {
    match entry()?.get_password() {
        Ok(t) => Ok(Some(t).filter(|t| !t.trim().is_empty())),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

/// The token to use: `HF_TOKEN` wins, then the keychain.
pub fn hf_token() -> Option<String> {
    from_env().or_else(|| from_keychain().ok().flatten())
}

/// Stores the token in the keychain.
pub fn set_hf_token(token: &str) -> Result<(), String> {
    let token = token.trim();
    if token.is_empty() {
        return Err("the token is empty".into());
    }
    entry()?.set_password(token).map_err(|e| e.to_string())
}

/// Removes the token from the keychain. No token there is not an error.
pub fn clear_hf_token() -> Result<(), String> {
    match entry()?.delete_credential() {
        Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(e.to_string()),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenSource {
    /// The `HF_TOKEN` environment variable.
    Environment,
    Keychain,
    None,
}

#[derive(Debug, Clone, Serialize)]
pub struct TokenStatus {
    pub source: TokenSource,
    /// Why the keychain could not be read, if it could not.
    pub keychain_error: Option<String>,
}

impl TokenStatus {
    pub fn is_set(&self) -> bool {
        self.source != TokenSource::None
    }
}

/// Where the token comes from. Never returns the token.
pub fn hf_token_status() -> TokenStatus {
    if from_env().is_some() {
        return TokenStatus { source: TokenSource::Environment, keychain_error: None };
    }
    match from_keychain() {
        Ok(Some(_)) => TokenStatus { source: TokenSource::Keychain, keychain_error: None },
        Ok(None) => TokenStatus { source: TokenSource::None, keychain_error: None },
        Err(e) => TokenStatus { source: TokenSource::None, keychain_error: Some(e) },
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenArgs {}

pub async fn token_status(_ctx: &Ctx, _args: TokenArgs) -> Result<TokenStatus, CmdError> {
    tokio::task::spawn_blocking(hf_token_status).await.map_err(|e| CmdError::failed(e.to_string()))
}

pub async fn token_clear(ctx: &Ctx, _args: TokenArgs) -> Result<TokenStatus, CmdError> {
    if ctx.policy.is_some() {
        return Err(CmdError::new(ErrorKind::Denied, "agents cannot change the stored Hugging Face token"));
    }
    tokio::task::spawn_blocking(clear_hf_token).await.map_err(|e| CmdError::failed(e.to_string()))?.map_err(CmdError::failed)?;
    token_status(ctx, TokenArgs {}).await
}

command!(
    StatusCmd,
    "hub.token.status",
    "Hugging Face token",
    "Whether a Hugging Face token is set and where it comes from (environment or keychain). Never returns the token.",
    Effect::Read,
    schema::object(json!({}), &[]),
    token_status
);

command!(
    ClearCmd,
    "hub.token.clear",
    "Remove Hugging Face token",
    "Removes the Hugging Face token from the keychain. A token in HF_TOKEN stays. The token is set with `llmcraft-cli token set` or in the app, never by an agent.",
    Effect::Files,
    schema::object(json!({}), &[]),
    token_clear
);
