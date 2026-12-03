//! Tests ohne echtes Internet: ein kleiner HTTP-Server auf 127.0.0.1 und eine
//! feste Namensauflösung. Loopback ist nur über die Testausnahme
//! `Fetcher::allow` erreichbar, die es außerhalb von `cfg(test)` nicht gibt.

use super::*;
use std::net::Ipv4Addr;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

const LOCAL: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);

/// Eine Anfrage, wie der Server sie gesehen hat.
#[derive(Debug, Clone)]
struct Seen {
    path: String,
    host: String,
}

type Handler = dyn Fn(&str, u16) -> Vec<u8> + Send + Sync;

struct Server {
    port: u16,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl Server {
    /// Startet einen Server; `handler(pfad, port)` liefert die rohe Antwort.
    async fn start(handler: impl Fn(&str, u16) -> Vec<u8> + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let handler: Arc<Handler> = Arc::new(handler);
        let log = seen.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { return };
                let handler = handler.clone();
                let log = log.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 1024];
                    while !buf.windows(4).any(|w| w == b"\r\n\r\n") {
                        match sock.read(&mut tmp).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => buf.extend_from_slice(&tmp[..n]),
                        }
                    }
                    let head = String::from_utf8_lossy(&buf).to_string();
                    let path = head.split_whitespace().nth(1).unwrap_or("/").to_string();
                    let host = head
                        .lines()
                        .find_map(|l| l.strip_prefix("host: ").or_else(|| l.strip_prefix("Host: ")))
                        .unwrap_or("")
                        .to_string();
                    log.lock().unwrap().push(Seen { path: path.clone(), host });
                    let resp = handler(&path, port);
                    let _ = sock.write_all(&resp).await;
                    let _ = sock.shutdown().await;
                });
            }
        });
        Self { port, seen }
    }

    fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }

    fn requests(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }
}

fn ok(content_type: &str, body: &[u8]) -> Vec<u8> {
    let mut r = format!("HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len())
        .into_bytes();
    r.extend_from_slice(body);
    r
}

fn redirect(status: u16, location: &str) -> Vec<u8> {
    format!("HTTP/1.1 {status} Umleitung\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").into_bytes()
}

/// Abruf mit Testausnahme für 127.0.0.1 (und nur dafür).
fn local_fetcher() -> Fetcher {
    Fetcher { allow: vec![LOCAL], ..Fetcher::default() }
}

fn is_blocked(r: &Result<Page, WebError>) -> bool {
    matches!(r, Err(WebError::Blocked { .. }))
}

#[tokio::test]
async fn fetches_html_as_text() {
    let s = Server::start(|_, _| {
        ok(
            "text/html; charset=utf-8",
            "<html><head><title>Testseite</title><script>geheim()</script></head><body><p>Hallo</p><style>p{}</style><p>Welt</p></body></html>".as_bytes(),
        )
    })
    .await;
    let page = local_fetcher().fetch(&s.url("/seite")).await.unwrap();
    assert_eq!(page.status, 200);
    assert_eq!(page.title.as_deref(), Some("Testseite"));
    assert_eq!(page.text, "Hallo\nWelt");
    assert!(!page.truncated);
    assert!(page.redirects.is_empty());
}

#[tokio::test]
async fn loopback_is_blocked_without_test_exception() {
    let s = Server::start(|_, _| ok("text/plain", b"darf nicht")).await;
    let r = Fetcher::default().fetch(&s.url("/")).await;
    assert!(is_blocked(&r), "{r:?}");
    assert!(s.requests().is_empty(), "es darf keine Verbindung entstehen");
}

#[tokio::test]
async fn ip_literal_spellings_are_normalised_and_blocked() {
    for u in [
        "http://127.0.0.1/",
        "http://2130706433/",
        "http://0x7f.1/",
        "http://0177.0.0.1/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:7f00:1]/",
        "http://[::ffff:a9fe:a9fe]/latest/meta-data/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[fd00:ec2::254]/",
        "http://100.100.100.200/",
        "http://10.1.2.3:8080/",
        "http://192.168.178.1/",
        "http://172.20.0.1/",
        "http://0.0.0.0/",
        "http://[::]/",
        "http://[fe80::1]/",
        "http://[fc00::1]/",
        "http://224.0.0.251/",
        "https://[ff02::fb]/",
    ] {
        let r = Fetcher::default().fetch(u).await;
        assert!(is_blocked(&r), "{u}: {r:?}");
    }
}

#[tokio::test]
async fn only_http_and_https() {
    for u in ["file:///etc/passwd", "ftp://example.com/", "gopher://example.com/", "data:text/plain,hallo", "javascript:alert(1)"] {
        let r = Fetcher::default().fetch(u).await;
        assert!(matches!(r, Err(WebError::InvalidUrl(_))), "{u}: {r:?}");
    }
}

#[tokio::test]
async fn name_is_resolved_once_and_connection_is_pinned() {
    // `.test` lässt sich nie echt auflösen: Der Abruf gelingt nur, wenn er mit
    // der selbst geprüften Adresse verbindet. Der `Host`-Kopf bleibt der Name.
    let s = Server::start(|_, _| ok("text/plain", b"gepinnt")).await;
    let mut f = local_fetcher();
    f.dns.push(("pinned.test".into(), vec![LOCAL]));
    let page = f.fetch(&format!("http://pinned.test:{}/x", s.port)).await.unwrap();
    assert_eq!(page.text, "gepinnt");
    let seen = s.requests();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].host, format!("pinned.test:{}", s.port));
}

#[tokio::test]
async fn every_resolved_address_is_checked() {
    // Eine öffentliche und eine private Adresse: Die private genügt zur Sperre,
    // egal an welcher Stelle sie steht.
    let s = Server::start(|_, _| ok("text/plain", b"nein")).await;
    for ips in [vec!["8.8.8.8", "10.0.0.1"], vec!["10.0.0.1", "8.8.8.8"], vec!["2606:4700::1", "::ffff:192.168.0.1"]] {
        let mut f = local_fetcher();
        f.dns.push(("mixed.test".into(), ips.iter().map(|s| s.parse().unwrap()).collect()));
        let r = f.fetch(&format!("http://mixed.test:{}/", s.port)).await;
        assert!(is_blocked(&r), "{ips:?}: {r:?}");
    }
    // Auch die Testausnahme hilft nicht, wenn eine weitere Adresse gesperrt ist.
    let mut f = local_fetcher();
    f.dns.push(("rebind.test".into(), vec![LOCAL, "169.254.169.254".parse().unwrap()]));
    let r = f.fetch(&format!("http://rebind.test:{}/", s.port)).await;
    match r {
        Err(WebError::Blocked { reason, .. }) => assert!(reason.contains("Metadaten"), "{reason}"),
        other => panic!("{other:?}"),
    }
    assert!(s.requests().is_empty());
}

#[tokio::test]
async fn redirect_to_blocked_address_is_refused() {
    let s = Server::start(|path, port| match path {
        "/meta" => redirect(302, "http://169.254.169.254/latest/meta-data/"),
        "/privat" => redirect(301, "http://192.168.0.1/admin"),
        "/v6" => redirect(307, &format!("http://[::1]:{port}/ziel")),
        "/gemappt" => redirect(308, &format!("http://[::ffff:127.0.0.2]:{port}/ziel")),
        "/tailscale" => redirect(303, "http://100.101.102.103/"),
        "/schema" => redirect(302, "file:///etc/passwd"),
        _ => ok("text/plain", b"Ziel"),
    })
    .await;
    for p in ["/meta", "/privat", "/v6", "/gemappt", "/tailscale"] {
        let r = local_fetcher().fetch(&s.url(p)).await;
        assert!(is_blocked(&r), "{p}: {r:?}");
    }
    let r = local_fetcher().fetch(&s.url("/schema")).await;
    assert!(matches!(r, Err(WebError::InvalidUrl(_))), "{r:?}");
    // Nur die erste Anfrage je Fall hat den Server erreicht, kein Ziel.
    assert!(s.requests().iter().all(|r| r.path != "/ziel"));
}

#[tokio::test]
async fn redirect_via_name_to_blocked_address_is_refused() {
    let s = Server::start(|_, _| redirect(302, "http://intern.test/")).await;
    let mut f = local_fetcher();
    f.dns.push(("intern.test".into(), vec!["10.0.0.5".parse().unwrap()]));
    let r = f.fetch(&s.url("/")).await;
    assert!(is_blocked(&r), "{r:?}");
}

#[tokio::test]
async fn follows_at_most_five_redirects() {
    let s = Server::start(|path, _| {
        let n: usize = path.trim_start_matches("/r/").parse().unwrap_or(0);
        if n > 0 {
            redirect(302, &format!("/r/{}", n - 1))
        } else {
            ok("text/plain", b"angekommen")
        }
    })
    .await;
    let page = local_fetcher().fetch(&s.url("/r/5")).await.unwrap();
    assert_eq!(page.text, "angekommen");
    assert_eq!(page.redirects.len(), 5);
    assert!(page.url.ends_with("/r/0"));
    let r = local_fetcher().fetch(&s.url("/r/6")).await;
    assert_eq!(r, Err(WebError::TooManyRedirects));
}

#[tokio::test]
async fn reads_at_most_two_megabytes() {
    let s = Server::start(|path, _| {
        let body = vec![b'a'; 3 * 1024 * 1024];
        if path == "/ohne-laenge" {
            let mut r = b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nConnection: close\r\n\r\n".to_vec();
            r.extend_from_slice(&body);
            r
        } else {
            ok("text/plain", &body)
        }
    })
    .await;
    for p in ["/gross", "/ohne-laenge"] {
        let page = local_fetcher().fetch(&s.url(p)).await.unwrap();
        assert_eq!(page.bytes_read, MAX_BYTES, "{p}");
        assert_eq!(page.text.len(), MAX_BYTES, "{p}");
        assert!(page.truncated, "{p}");
    }
    // Kleiner als das Limit: vollständig, nicht abgeschnitten.
    let s = Server::start(|_, _| ok("text/plain", &[b'b'; 1000])).await;
    let page = local_fetcher().fetch(&s.url("/")).await.unwrap();
    assert_eq!(page.bytes_read, 1000);
    assert!(!page.truncated);
    // Ein eigenes, kleineres Limit gilt ebenso; ein größeres nicht.
    let s = Server::start(|_, _| ok("text/plain", &[b'c'; 5000])).await;
    let page = local_fetcher().with_max_bytes(100).fetch(&s.url("/")).await.unwrap();
    assert_eq!(page.bytes_read, 100);
    assert!(page.truncated);
    assert_eq!(local_fetcher().with_max_bytes(usize::MAX).max_bytes, MAX_BYTES);
}

#[tokio::test]
async fn slow_server_hits_timeout() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        // Annehmen, aber nie antworten.
        let mut held = Vec::new();
        while let Ok((sock, _)) = listener.accept().await {
            held.push(sock);
        }
    });
    let r = local_fetcher().with_timeout(Duration::from_millis(300)).fetch(&format!("http://127.0.0.1:{port}/")).await;
    assert_eq!(r, Err(WebError::Timeout));
}

#[tokio::test]
async fn binary_content_and_http_errors_are_reported() {
    let s = Server::start(|path, _| match path {
        "/pdf" => ok("application/pdf", b"%PDF-1.7"),
        "/fehlt" => b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(),
        _ => ok("application/json", br#"{"a":1}"#),
    })
    .await;
    assert_eq!(local_fetcher().fetch(&s.url("/pdf")).await, Err(WebError::UnsupportedContent("application/pdf".into())));
    assert_eq!(local_fetcher().fetch(&s.url("/fehlt")).await, Err(WebError::Http(404)));
    assert_eq!(local_fetcher().fetch(&s.url("/json")).await.unwrap().text, r#"{"a":1}"#);
}

#[tokio::test]
async fn fetch_needs_its_own_switch() {
    let r = local_fetcher().fetch_checked(&Config::default(), "http://127.0.0.1/").await;
    assert!(matches!(r, Err(WebError::Disabled(m)) if m.contains(ENV_FETCH)));
}

#[tokio::test]
async fn search_is_off_without_searxng() {
    let r = search(&Config::default(), "rust", 5).await;
    assert!(matches!(r, Err(WebError::Disabled(m)) if m.contains(ENV_SEARXNG)));
    let h = health(&Config::default()).await;
    assert!(h.searxng.is_none());
    assert_eq!(h.searxng_reachable.certainty, llmc_core::Certainty::Unsupported);
}

#[tokio::test]
async fn search_uses_searxng_json_api() {
    let body = serde_json::json!({
        "query": "rust",
        "results": [
            {"title": " Rust ", "url": "https://www.rust-lang.org/", "content": " Eine Sprache ", "engine": "x"},
            {"title": "ohne Ausschnitt", "url": "https://example.org/"},
            {"title": "ohne URL", "url": ""},
            {"title": "Dritter", "url": "https://example.com/", "content": "c"},
        ]
    })
    .to_string();
    let s = Server::start(move |path, _| {
        if path.starts_with("/searx/search?") {
            ok("application/json", body.as_bytes())
        } else {
            b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec()
        }
    })
    .await;
    // Ohne `/` am Ende: `search` wird angehängt, nicht ersetzt.
    let cfg = Config { searxng: Some(format!("http://127.0.0.1:{}/searx", s.port)), fetch_enabled: false };
    let hits = search(&cfg, "  rust  ", 2).await.unwrap();
    assert_eq!(
        hits,
        vec![
            SearchHit { title: "Rust".into(), url: "https://www.rust-lang.org/".into(), snippet: "Eine Sprache".into() },
            SearchHit { title: "ohne Ausschnitt".into(), url: "https://example.org/".into(), snippet: String::new() },
        ]
    );
    let all = search(&cfg, "rust", 50).await.unwrap();
    assert_eq!(all.len(), 3, "leere URLs fallen weg");
    let req = &s.requests()[0];
    assert!(req.path.contains("q=rust") && req.path.contains("format=json"), "{}", req.path);

    let h = health(&cfg).await;
    assert_eq!(h.searxng_reachable.value, Some(true));

    // JSON nicht freigeschaltet: SearXNG antwortet mit 403, die Meldung sagt, was zu tun ist.
    let cfg = Config { searxng: Some(format!("http://127.0.0.1:{}/", s.port)), fetch_enabled: false };
    let e = search(&cfg, "rust", 5).await.unwrap_err();
    assert!(e.to_string().contains("search.formats"), "{e}");
    assert_eq!(health(&cfg).await.searxng_reachable.value, Some(false));
}

#[test]
fn searxng_address_is_validated_and_redacted() {
    let cfg = Config { searxng: Some("ftp://x/".into()), fetch_enabled: false };
    assert!(matches!(cfg.searxng_url(), Err(WebError::InvalidUrl(_))));
    let cfg = Config { searxng: Some("http://nutzer:geheim@localhost:8888".into()), fetch_enabled: false };
    let u = cfg.searxng_url().unwrap();
    assert_eq!(u.path(), "/");
    assert!(!redacted(&u).contains("geheim"));
}
