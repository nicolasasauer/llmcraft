//! Web-Recherche für LLM Craft (KONZEPT 7.6 Nr. 8): Websuche über eine lokale
//! SearXNG-Instanz und ein abgesicherter Seitenabruf. Beides ist standardmäßig
//! aus.
//!
//! * **Suche:** nur, wenn `LLMCRAFT_SEARXNG` auf eine Instanz zeigt. Die Anfrage
//!   geht an deren JSON-API; zurück kommen Titel, URL und Ausschnitt.
//! * **Seitenabruf:** nur mit `LLMCRAFT_WEB_FETCH=1`. Der Abruf löst den Namen
//!   selbst auf, prüft **jede** aufgelöste IP und verbindet dann genau mit diesen
//!   Adressen (SNI und `Host` bleiben der Name). Ein DNS-Rebinding zwischen
//!   Prüfung und Verbindung greift damit nicht. Umleitungen verfolgt der Abruf
//!   selbst, mit neuer Prüfung je Sprung. Gelesen werden höchstens
//!   [`MAX_BYTES`], mit Zeitlimit; HTML wird zu schlichtem Text.
//!
//! Die Freigabe jedes einzelnen Aufrufs durch den Nutzer gehört zur
//! Agent-Schleife, nicht hierher.

mod addr;
mod html;

pub use addr::blocked_reason;
pub use html::{title as html_title, to_text as html_to_text};

use llmc_core::Fact;
use reqwest::header::{HeaderValue, CONTENT_TYPE, LOCATION};
use reqwest::{redirect::Policy, Url};
use serde::{Deserialize, Serialize};
use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

/// Adresse der SearXNG-Instanz, z. B. `http://localhost:8888`.
pub const ENV_SEARXNG: &str = "LLMCRAFT_SEARXNG";
/// Gibt den Seitenabruf frei (`1`, `true`, `ja`, `yes`, `on`).
pub const ENV_FETCH: &str = "LLMCRAFT_WEB_FETCH";
/// Höchstens so viele Bytes liest ein Seitenabruf.
pub const MAX_BYTES: usize = 2 * 1024 * 1024;
/// Höchstens so viele Umleitungen folgt ein Seitenabruf.
pub const MAX_REDIRECTS: usize = 5;
/// Gesamtzeit für einen Seitenabruf samt Umleitungen.
pub const FETCH_TIMEOUT: Duration = Duration::from_secs(20);
/// Höchstzahl der Suchtreffer, die ein Aufruf verlangen kann.
pub const MAX_RESULTS: usize = 20;

const USER_AGENT: &str = concat!("llmcraft/", env!("CARGO_PKG_VERSION"));

mod hostname {
    pub use reqwest::Url;
    // Host einer Adresse: Name oder IP-Literal. `Url` normalisiert Schreibweisen
    // wie `0x7f.1` oder `2130706433` bereits zu `127.0.0.1`.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum Host {
        Domain(String),
        Ip(std::net::IpAddr),
    }

    pub fn host(u: &Url) -> Option<Host> {
        let h = u.host_str()?;
        // IPv6-Literale stehen in eckigen Klammern.
        let bare = h.strip_prefix('[').and_then(|s| s.strip_suffix(']')).unwrap_or(h);
        match bare.parse::<std::net::IpAddr>() {
            Ok(ip) => Some(Host::Ip(ip)),
            Err(_) => Some(Host::Domain(h.to_string())),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum WebError {
    /// Das Werkzeug ist nicht freigegeben oder nicht eingerichtet.
    #[error("{0}")]
    Disabled(String),
    #[error("ungültige Adresse: {0}")]
    InvalidUrl(String),
    #[error("{host} ist gesperrt: {ip} liegt im Bereich {reason}")]
    Blocked { host: String, ip: IpAddr, reason: String },
    #[error("mehr als {MAX_REDIRECTS} Umleitungen")]
    TooManyRedirects,
    #[error("HTTP {0}")]
    Http(u16),
    #[error("Zeitlimit überschritten")]
    Timeout,
    #[error("Inhaltstyp {0} wird nicht unterstützt (nur Text und HTML)")]
    UnsupportedContent(String),
    #[error("{0}")]
    Network(String),
}

fn net_err(e: reqwest::Error) -> WebError {
    if e.is_timeout() {
        WebError::Timeout
    } else {
        // Ohne URL, damit Zugangsdaten aus der Adresse nicht in Meldungen landen.
        WebError::Network(e.without_url().to_string())
    }
}

/// Einstellungen aus der Umgebung.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Config {
    /// Rohwert von `LLMCRAFT_SEARXNG`; `None` heißt: Suche aus.
    pub searxng: Option<String>,
    /// `LLMCRAFT_WEB_FETCH` ist gesetzt.
    pub fetch_enabled: bool,
}

impl Config {
    pub fn from_env() -> Self {
        let searxng = std::env::var(ENV_SEARXNG).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
        let fetch_enabled = std::env::var(ENV_FETCH).is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "ja" | "yes" | "on")
        });
        Self { searxng, fetch_enabled }
    }

    /// Adresse der SearXNG-Instanz, mit `/` am Ende, damit `search` angehängt
    /// und nicht ersetzt wird.
    pub fn searxng_url(&self) -> Result<Url, WebError> {
        let raw = self.searxng.as_deref().ok_or_else(|| {
            WebError::Disabled(format!(
                "Websuche ist aus: {ENV_SEARXNG} ist nicht gesetzt (z. B. auf eine lokale SearXNG-Instanz wie http://localhost:8888)"
            ))
        })?;
        let mut url = Url::parse(raw).map_err(|e| WebError::InvalidUrl(format!("{ENV_SEARXNG}: {e}")))?;
        if !matches!(url.scheme(), "http" | "https") {
            return Err(WebError::InvalidUrl(format!("{ENV_SEARXNG}: nur http und https")));
        }
        if !url.path().ends_with('/') {
            let p = format!("{}/", url.path());
            url.set_path(&p);
        }
        url.set_query(None);
        url.set_fragment(None);
        Ok(url)
    }

    fn require_fetch(&self) -> Result<(), WebError> {
        if self.fetch_enabled {
            Ok(())
        } else {
            Err(WebError::Disabled(format!("Seitenabruf ist aus: mit {ENV_FETCH}=1 freigeben")))
        }
    }
}

/// Adresse ohne Passwort, für Anzeige und Berichte.
pub fn redacted(url: &Url) -> String {
    let mut u = url.clone();
    if u.password().is_some() {
        let _ = u.set_password(Some("***"));
    }
    u.to_string()
}

// ---------------------------------------------------------------- Suche

/// Ein Suchtreffer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchHit {
    pub title: String,
    pub url: String,
    /// Ausschnitt, wie ihn die Suchmaschine liefert (kann leer sein).
    pub snippet: String,
}

#[derive(Deserialize)]
struct SearxResponse {
    #[serde(default)]
    results: Vec<SearxResult>,
}

#[derive(Deserialize)]
struct SearxResult {
    #[serde(default)]
    title: String,
    #[serde(default)]
    url: String,
    #[serde(default)]
    content: Option<String>,
}

fn searx_client() -> Result<reqwest::Client, WebError> {
    reqwest::Client::builder()
        // Die Instanz ist lokal: kein System-Proxy, keine Umleitungen.
        .no_proxy()
        .redirect(Policy::none())
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(15))
        .user_agent(USER_AGENT)
        .build()
        .map_err(net_err)
}

async fn searx_get(base: &Url, query: &str) -> Result<SearxResponse, WebError> {
    let mut url = base.join("search").map_err(|e| WebError::InvalidUrl(e.to_string()))?;
    url.query_pairs_mut().append_pair("q", query).append_pair("format", "json");
    let resp = searx_client()?.get(url).header("Accept", "application/json").send().await.map_err(net_err)?;
    let status = resp.status();
    if status.as_u16() == 403 {
        return Err(WebError::Network(
            "SearXNG antwortet mit HTTP 403: JSON-Ausgabe freischalten (settings.yml: search.formats um json ergänzen)".into(),
        ));
    }
    if !status.is_success() {
        return Err(WebError::Http(status.as_u16()));
    }
    let (body, _) = read_limited(resp, MAX_BYTES).await?;
    serde_json::from_slice(&body).map_err(|e| WebError::Network(format!("SearXNG-Antwort ist kein gültiges JSON: {e}")))
}

/// Sucht über SearXNG und gibt höchstens `limit` Treffer zurück.
pub async fn search(config: &Config, query: &str, limit: usize) -> Result<Vec<SearchHit>, WebError> {
    let base = config.searxng_url()?;
    let query = query.trim();
    if query.is_empty() {
        return Err(WebError::InvalidUrl("Suchtext ist leer".into()));
    }
    let limit = limit.clamp(1, MAX_RESULTS);
    let resp = searx_get(&base, query).await?;
    Ok(resp
        .results
        .into_iter()
        .filter(|r| !r.url.is_empty())
        .take(limit)
        .map(|r| SearchHit {
            title: r.title.trim().to_string(),
            url: r.url,
            snippet: r.content.map(|c| c.trim().to_string()).unwrap_or_default(),
        })
        .collect())
}

// ---------------------------------------------------------------- Abruf

/// Ergebnis eines Seitenabrufs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Page {
    /// Adresse nach allen Umleitungen.
    pub url: String,
    pub status: u16,
    pub content_type: Option<String>,
    pub title: Option<String>,
    /// Text der Seite (HTML ohne Tags, Skripte und Stile).
    pub text: String,
    /// Gelesene Bytes des Körpers.
    pub bytes_read: usize,
    /// Die Seite war größer als das Limit; der Rest wurde nicht gelesen.
    pub truncated: bool,
    /// Die Umleitungen der Reihe nach.
    pub redirects: Vec<String>,
}

/// Abgesicherter Seitenabruf. [`Fetcher::default`] nutzt die festen Grenzen.
#[derive(Debug, Clone)]
pub struct Fetcher {
    max_bytes: usize,
    timeout: Duration,
    max_redirects: usize,
    /// Nur im Test: Adressen, die trotz Sperre erlaubt sind (lokaler Testserver).
    #[cfg(test)]
    allow: Vec<IpAddr>,
    /// Nur im Test: feste Namensauflösung ohne echtes DNS.
    #[cfg(test)]
    dns: Vec<(String, Vec<IpAddr>)>,
}

impl Default for Fetcher {
    fn default() -> Self {
        Self {
            max_bytes: MAX_BYTES,
            timeout: FETCH_TIMEOUT,
            max_redirects: MAX_REDIRECTS,
            #[cfg(test)]
            allow: Vec::new(),
            #[cfg(test)]
            dns: Vec::new(),
        }
    }
}

impl Fetcher {
    /// Kürzeres Zeitlimit (nie länger als [`FETCH_TIMEOUT`]).
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout.min(FETCH_TIMEOUT);
        self
    }

    /// Kleineres Größenlimit (nie größer als [`MAX_BYTES`]).
    pub fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes.min(MAX_BYTES);
        self
    }

    /// Ruft `url` ab, wenn der Seitenabruf in `config` freigegeben ist.
    pub async fn fetch_checked(&self, config: &Config, url: &str) -> Result<Page, WebError> {
        config.require_fetch()?;
        self.fetch(url).await
    }

    /// Ruft `url` ab, ohne die Freigabe zu prüfen. Die Adressprüfung gilt immer.
    pub async fn fetch(&self, url: &str) -> Result<Page, WebError> {
        let url = Url::parse(url.trim()).map_err(|e| WebError::InvalidUrl(e.to_string()))?;
        match tokio::time::timeout(self.timeout, self.fetch_inner(url)).await {
            Ok(r) => r,
            Err(_) => Err(WebError::Timeout),
        }
    }

    fn check_ip(&self, ip: IpAddr) -> Option<&'static str> {
        #[cfg(test)]
        if self.allow.contains(&ip) {
            return None;
        }
        blocked_reason(ip)
    }

    async fn lookup(&self, name: &str, port: u16) -> Result<Vec<IpAddr>, WebError> {
        #[cfg(test)]
        if let Some((_, ips)) = self.dns.iter().find(|(n, _)| n == name) {
            return Ok(ips.clone());
        }
        let addrs = tokio::net::lookup_host((name, port))
            .await
            .map_err(|e| WebError::Network(format!("{name} nicht auflösbar: {e}")))?;
        Ok(addrs.map(|a| a.ip()).collect())
    }

    /// Löst den Host auf und prüft jede Adresse. Eine gesperrte genügt zur Ablehnung.
    async fn resolve_checked(&self, url: &Url) -> Result<(hostname::Host, Vec<SocketAddr>), WebError> {
        if !matches!(url.scheme(), "http" | "https") {
            return Err(WebError::InvalidUrl(format!("Schema {:?} nicht erlaubt, nur http und https", url.scheme())));
        }
        let host = hostname::host(url).ok_or_else(|| WebError::InvalidUrl("Adresse ohne Host".into()))?;
        let port = url.port_or_known_default().ok_or_else(|| WebError::InvalidUrl("Adresse ohne Port".into()))?;
        let ips = match &host {
            hostname::Host::Ip(ip) => vec![*ip],
            hostname::Host::Domain(name) => self.lookup(name, port).await?,
        };
        if ips.is_empty() {
            return Err(WebError::Network(format!("{} hat keine Adresse", url.host_str().unwrap_or_default())));
        }
        for ip in &ips {
            if let Some(reason) = self.check_ip(*ip) {
                return Err(WebError::Blocked {
                    host: url.host_str().unwrap_or_default().to_string(),
                    ip: *ip,
                    reason: reason.to_string(),
                });
            }
        }
        Ok((host, ips.into_iter().map(|ip| SocketAddr::new(ip, port)).collect()))
    }

    /// Client für genau einen Sprung: verbindet nur mit den geprüften Adressen.
    fn client_for(&self, host: &hostname::Host, addrs: &[SocketAddr]) -> Result<reqwest::Client, WebError> {
        let mut b = reqwest::Client::builder()
            // Ein Proxy würde selbst auflösen und die Prüfung umgehen.
            .no_proxy()
            .redirect(Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .timeout(self.timeout)
            .user_agent(USER_AGENT);
        if let hostname::Host::Domain(name) = host {
            // Name bleibt für SNI und `Host`, verbunden wird mit diesen Adressen.
            b = b.resolve_to_addrs(name, addrs);
        }
        b.build().map_err(net_err)
    }

    async fn fetch_inner(&self, mut url: Url) -> Result<Page, WebError> {
        let mut redirects = Vec::new();
        loop {
            let (host, addrs) = self.resolve_checked(&url).await?;
            let client = self.client_for(&host, &addrs)?;
            let resp = client
                .get(url.clone())
                .header("Accept", "text/html, text/plain;q=0.9, */*;q=0.1")
                .send()
                .await
                .map_err(net_err)?;
            let status = resp.status().as_u16();
            if matches!(status, 301 | 302 | 303 | 307 | 308) {
                let Some(loc) = resp.headers().get(LOCATION).and_then(|v| v.to_str().ok()) else {
                    return Err(WebError::Network(format!("HTTP {status} ohne Ziel")));
                };
                if redirects.len() >= self.max_redirects {
                    return Err(WebError::TooManyRedirects);
                }
                let next = url.join(loc).map_err(|e| WebError::InvalidUrl(format!("Umleitung auf {loc:?}: {e}")))?;
                redirects.push(next.to_string());
                url = next;
                continue;
            }
            if status >= 400 {
                return Err(WebError::Http(status));
            }
            let content_type = resp.headers().get(CONTENT_TYPE).and_then(|v: &HeaderValue| v.to_str().ok()).map(str::to_string);
            let (body, truncated) = read_limited(resp, self.max_bytes).await?;
            let (title, text) = render(content_type.as_deref(), &body)?;
            return Ok(Page {
                url: url.to_string(),
                status,
                content_type,
                title,
                text,
                bytes_read: body.len(),
                truncated,
                redirects,
            });
        }
    }
}

/// Liest höchstens `max` Bytes; der Rest bleibt ungelesen.
async fn read_limited(mut resp: reqwest::Response, max: usize) -> Result<(Vec<u8>, bool), WebError> {
    let mut body = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(net_err)? {
        let room = max - body.len();
        if chunk.len() > room {
            body.extend_from_slice(&chunk[..room]);
            return Ok((body, true));
        }
        body.extend_from_slice(&chunk);
        if body.len() == max {
            // Genau am Limit: Ob noch etwas kommt, wird nicht mehr gelesen.
            return Ok((body, true));
        }
    }
    Ok((body, false))
}

fn render(content_type: Option<&str>, body: &[u8]) -> Result<(Option<String>, String), WebError> {
    let ct = content_type.map(|c| c.split(';').next().unwrap_or("").trim().to_ascii_lowercase());
    let text = String::from_utf8_lossy(body);
    let looks_html = || text.trim_start().get(..1) == Some("<");
    let is_html = match ct.as_deref() {
        Some("text/html") | Some("application/xhtml+xml") => true,
        Some(c) if c.starts_with("text/") || c.ends_with("json") || c.ends_with("+json") || c.ends_with("xml") => false,
        Some("") | None => {
            if std::str::from_utf8(body).is_err() && !body.is_empty() {
                return Err(WebError::UnsupportedContent("unbekannt (binär)".into()));
            }
            looks_html()
        }
        Some(c) => return Err(WebError::UnsupportedContent(c.to_string())),
    };
    if is_html {
        Ok((html::title(&text), html::to_text(&text)))
    } else {
        Ok((None, text.into_owned()))
    }
}

// ---------------------------------------------------------------- Diagnose

/// Zustand der Recherche für `doctor`.
#[derive(Debug, Clone, Serialize)]
pub struct ResearchHealth {
    /// SearXNG-Adresse (ohne Passwort), falls gesetzt.
    pub searxng: Option<String>,
    /// Antwortet die Instanz auf eine Suche im JSON-Format?
    pub searxng_reachable: Fact<bool>,
    /// Seitenabruf freigegeben.
    pub fetch_enabled: bool,
}

pub async fn health(config: &Config) -> ResearchHealth {
    let searxng_reachable = match config.searxng_url() {
        Err(WebError::Disabled(_)) => Fact::unsupported(format!("{ENV_SEARXNG} nicht gesetzt")),
        Err(e) => Fact::known_with_note(false, e.to_string()),
        Ok(base) => match searx_get(&base, "llmcraft").await {
            Ok(_) => Fact::known(true),
            Err(e) => Fact::known_with_note(false, e.to_string()),
        },
    };
    ResearchHealth {
        searxng: config.searxng_url().ok().map(|u| redacted(&u)),
        searxng_reachable,
        fetch_enabled: config.fetch_enabled,
    }
}

#[cfg(test)]
mod tests;
