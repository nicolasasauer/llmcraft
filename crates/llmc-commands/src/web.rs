//! Web-Recherche: `web.search` (über SearXNG) und `web.fetch` (abgesicherter
//! Seitenabruf). Beide sind standardmäßig aus und lehnen dann mit Grund ab.
//!
//! Die Freigabe jedes einzelnen Aufrufs durch den Nutzer gehört zur späteren
//! Agent-Schleife; hier gilt nur die Freigabe über die Umgebung.

use crate::{command, schema, CmdError, Ctx, Effect, ErrorKind};
use llmc_web::{Config, Fetcher, Page, SearchHit, WebError};
use serde::Deserialize;
use serde_json::json;

fn default_limit() -> u32 {
    5
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebSearchArgs {
    pub query: String,
    #[serde(default = "default_limit")]
    pub limit: u32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebFetchArgs {
    pub url: String,
}

fn cmd_err(e: WebError) -> CmdError {
    let kind = match &e {
        WebError::Disabled(_) => ErrorKind::Unsupported,
        WebError::InvalidUrl(_) | WebError::Blocked { .. } => ErrorKind::InvalidArgs,
        _ => ErrorKind::Failed,
    };
    CmdError::new(kind, e.to_string())
}

/// Bricht ab, sobald `ctx.cancel` ausgelöst wird, auch beim direkten Aufruf
/// der typisierten Funktion ohne [`crate::Registry::run`].
async fn cancellable<T>(ctx: &Ctx, f: impl std::future::Future<Output = Result<T, CmdError>>) -> Result<T, CmdError> {
    tokio::select! {
        biased;
        _ = ctx.cancel.cancelled() => Err(CmdError::cancelled()),
        r = f => r,
    }
}

pub async fn web_search(ctx: &Ctx, args: WebSearchArgs) -> Result<Vec<SearchHit>, CmdError> {
    cancellable(ctx, web_search_with(&Config::from_env(), args)).await
}

/// Wie [`web_search`], mit vorgegebener Einstellung statt der Umgebung.
pub async fn web_search_with(config: &Config, args: WebSearchArgs) -> Result<Vec<SearchHit>, CmdError> {
    if args.query.trim().is_empty() {
        return Err(CmdError::invalid("query ist leer"));
    }
    if !(1..=llmc_web::MAX_RESULTS as u32).contains(&args.limit) {
        return Err(CmdError::invalid(format!("limit muss zwischen 1 und {} liegen", llmc_web::MAX_RESULTS)));
    }
    llmc_web::search(config, &args.query, args.limit as usize).await.map_err(cmd_err)
}

pub async fn web_fetch(ctx: &Ctx, args: WebFetchArgs) -> Result<Page, CmdError> {
    cancellable(ctx, web_fetch_with(&Config::from_env(), args)).await
}

/// Wie [`web_fetch`], mit vorgegebener Einstellung statt der Umgebung.
pub async fn web_fetch_with(config: &Config, args: WebFetchArgs) -> Result<Page, CmdError> {
    Fetcher::default().fetch_checked(config, &args.url).await.map_err(cmd_err)
}

command!(
    SearchCmd,
    "web.search",
    "Websuche",
    "Sucht über die lokale SearXNG-Instanz aus LLMCRAFT_SEARXNG und liefert Titel, URL und Ausschnitt. Ohne LLMCRAFT_SEARXNG ist die Suche aus.",
    Effect::Network,
    schema::object(
        json!({
            "query": schema::string("Suchtext"),
            "limit": schema::integer("Höchstzahl der Treffer (Vorgabe 5)", 1, llmc_web::MAX_RESULTS as u64),
        }),
        &["query"]
    ),
    web_search
);

command!(
    FetchCmd,
    "web.fetch",
    "Seite abrufen",
    "Ruft eine http(s)-Seite ab und gibt ihren Text zurück (höchstens 2 MB, höchstens 5 Umleitungen). Lokale, private und Metadaten-Adressen sind gesperrt. Nur mit LLMCRAFT_WEB_FETCH=1.",
    Effect::Network,
    schema::object(json!({ "url": schema::string("Adresse, nur http oder https") }), &["url"]),
    web_fetch
);

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn search_without_searxng_is_unsupported_with_reason() {
        let e = web_search_with(&Config::default(), WebSearchArgs { query: "rust".into(), limit: 5 }).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::Unsupported);
        assert!(e.message.contains(llmc_web::ENV_SEARXNG), "{}", e.message);
    }

    #[tokio::test]
    async fn fetch_without_switch_is_unsupported_with_reason() {
        let e = web_fetch_with(&Config::default(), WebFetchArgs { url: "https://example.org/".into() }).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::Unsupported);
        assert!(e.message.contains(llmc_web::ENV_FETCH), "{}", e.message);
    }

    #[tokio::test]
    async fn blocked_address_is_invalid_argument() {
        let cfg = Config { searxng: None, fetch_enabled: true };
        let e = web_fetch_with(&cfg, WebFetchArgs { url: "http://169.254.169.254/".into() }).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::InvalidArgs);
        assert!(e.message.contains("Metadaten"), "{}", e.message);
    }

    #[tokio::test]
    async fn limit_is_checked() {
        let cfg = Config { searxng: Some("http://localhost:8888".into()), fetch_enabled: false };
        let e = web_search_with(&cfg, WebSearchArgs { query: "x".into(), limit: 0 }).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::InvalidArgs);
    }

    #[tokio::test]
    async fn cancelled_context_stops_web_commands() {
        let ctx = Ctx::with_defaults();
        ctx.cancel.cancel();
        let e = web_fetch(&ctx, WebFetchArgs { url: "https://example.org/".into() }).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::Cancelled);
        let e = web_search(&ctx, WebSearchArgs { query: "rust".into(), limit: 5 }).await.unwrap_err();
        assert_eq!(e.kind, ErrorKind::Cancelled);
    }

    #[test]
    fn both_commands_are_network() {
        let r = crate::Registry::with_defaults();
        for id in ["web.search", "web.fetch"] {
            assert_eq!(r.get(id).unwrap().spec().effect, Effect::Network, "{id}");
        }
    }
}
