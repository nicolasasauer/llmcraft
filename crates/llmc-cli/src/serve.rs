//! `serve`: OpenAI-kompatibler API-Server (`/v1/models`, `/v1/chat/completions`,
//! `/v1/embeddings`).
//!
//! Damit nutzen die anderen Crafts und fremde Werkzeuge (Continue, Aider,
//! Open WebUI …) die lokale KI, ohne dass Ollama oder LM Studio laufen müssen.
//!
//! * Standardmäßig nur `127.0.0.1`. Wer auf einer anderen Adresse lauscht,
//!   muss ein Token setzen (`--token` oder `LLMCRAFT_API_TOKEN`).
//! * Auf localhost muss der `Host`-Kopf zu localhost passen. Das wehrt
//!   DNS-Rebinding ab: Eine fremde Webseite kann den Browser sonst dazu
//!   bringen, den lokalen Server anzusprechen und die Antworten zu lesen.
//! * Parameter, die das Ergebnis ändern würden und nicht unterstützt sind,
//!   werden mit `400` und Grund abgelehnt (`n > 1`, `tools`, `logprobs`,
//!   `response_format` außer Text). `stop` wird unterstützt. Reine
//!   Feineinstellungen und unbekannte Zusatzfelder werden toleriert.
//! * Denkschritte kommen getrennt als `reasoning_content`.
//! * `/v1/embeddings` nimmt `input` als Text oder Liste von Texten und liefert
//!   `float` oder `base64` (f32, Little Endian). Token-Listen als `input` und
//!   `dimensions` werden mit `400` abgelehnt.
//! * Trennt der Client die Verbindung, endet die Rechnung (mit und ohne Stream).

use crate::ui;
use anyhow::{bail, Context, Result};
use clap::Args;
use futures_util::StreamExt;
use llmc_core::{ChatMessage, ChatRequest, Event, LoadOptions, Role, Sampling};
use llmc_engine::{EmbedError, EmbedRequest, Embeddings, Engine};
use serde_json::{json, Value};
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

#[derive(Args)]
pub struct ServeArgs {
    /// Port
    #[arg(long, default_value_t = 11500)]
    pub port: u16,
    /// Adresse; alles außer 127.0.0.1/::1 braucht ein Token
    #[arg(long, default_value = "127.0.0.1")]
    pub host: IpAddr,
    /// Zugangs-Token (Bearer); Pflicht außerhalb von localhost
    #[arg(long, env = "LLMCRAFT_API_TOKEN", hide_env_values = true)]
    pub token: Option<String>,
    /// Kontextlänge für geladene Modelle
    #[arg(long)]
    pub ctx: Option<u32>,
}

const MAX_BODY: usize = 16 * 1024 * 1024;

struct State {
    engine: Engine,
    token: Option<String>,
    ctx: Option<u32>,
    /// Lauscht nur auf localhost: dann muss der `Host`-Kopf dazu passen.
    loopback: bool,
}

/// Höchstens so viele Stopptexte je Anfrage.
const MAX_STOP: usize = 16;

/// Vergleicht zwei Tokens, ohne über die Laufzeit zu verraten, wie viele
/// Zeichen am Anfang stimmen.
fn same_token(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut diff = a.len() ^ b.len();
    for i in 0..a.len().max(b.len()) {
        diff |= (a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0)) as usize;
    }
    diff == 0
}

/// Gehört dieser `Host`-Kopf zu localhost? (Name oder Adresse, Port egal.)
fn is_local_host(host: &str) -> bool {
    let host = host.trim();
    let name = match host.strip_prefix('[') {
        // IPv6 in Klammern, evtl. mit Port dahinter
        Some(rest) => rest.split(']').next().unwrap_or(""),
        None => host.rsplit_once(':').map_or(host, |(h, port)| if port.bytes().all(|b| b.is_ascii_digit()) { h } else { host }),
    };
    name.eq_ignore_ascii_case("localhost") || name.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

pub async fn run(args: ServeArgs, json_out: bool) -> Result<i32> {
    if !args.host.is_loopback() && args.token.as_deref().is_none_or(|t| t.trim().is_empty()) {
        bail!("{} ist von außen erreichbar; dafür --token oder LLMCRAFT_API_TOKEN setzen", args.host);
    }
    let addr = SocketAddr::new(args.host, args.port);
    let listener = TcpListener::bind(addr).await.with_context(|| format!("{addr} ist belegt oder nicht erlaubt"))?;
    let state = Arc::new(State {
        engine: Engine::with_defaults(),
        token: args.token.clone().filter(|t| !t.trim().is_empty()),
        ctx: args.ctx,
        loopback: args.host.is_loopback(),
    });
    if json_out {
        println!("{}", json!({"listening": format!("http://{addr}/v1")}));
    } else {
        eprintln!("{} http://{addr}/v1", ui::green("LLM Craft API läuft auf"));
        eprintln!(
            "{}",
            ui::dim("OpenAI-kompatibel: GET /v1/models, POST /v1/chat/completions, POST /v1/embeddings · Strg+C beendet")
        );
    }
    loop {
        tokio::select! {
            acc = listener.accept() => {
                let (stream, _) = match acc {
                    Ok(a) => a,
                    Err(_) => continue,
                };
                let state = state.clone();
                tokio::spawn(async move {
                    let _ = handle(stream, state).await;
                });
            }
            _ = tokio::signal::ctrl_c() => break,
        }
    }
    state.engine.shutdown().await;
    Ok(0)
}

struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

async fn read_request(s: &mut TcpStream) -> Result<Option<Request>> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let head_end = loop {
        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break p;
        }
        if buf.len() > 64 * 1024 {
            bail!("Kopfzeilen zu lang");
        }
        let n = s.read(&mut tmp).await?;
        if n == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let first = lines.next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':').map(|(k, v)| (k.trim().to_string(), v.trim().to_string())))
        .collect();
    let len: usize = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.parse().ok())
        .unwrap_or(0);
    if len > MAX_BODY {
        bail!("Anfrage zu groß");
    }
    let mut body = buf[head_end + 4..].to_vec();
    // Manche Clients (curl bei größeren Anfragen) warten auf diese Zusage, bevor sie den Rumpf senden.
    let expects_continue =
        headers.iter().any(|(k, v)| k.eq_ignore_ascii_case("expect") && v.eq_ignore_ascii_case("100-continue"));
    if expects_continue && body.len() < len {
        s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").await?;
        s.flush().await?;
    }
    while body.len() < len {
        let n = s.read(&mut tmp).await?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(len);
    Ok(Some(Request { method, path, headers, body }))
}

async fn respond(s: &mut TcpStream, status: u16, body: &Value) -> Result<()> {
    let text = body.to_string();
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Internal Server Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        text.len()
    );
    s.write_all(head.as_bytes()).await?;
    s.write_all(text.as_bytes()).await?;
    s.flush().await?;
    Ok(())
}

fn error(message: impl Into<String>, kind: &str) -> Value {
    json!({"error": {"message": message.into(), "type": kind}})
}

async fn handle(mut s: TcpStream, state: Arc<State>) -> Result<()> {
    let Some(req) = read_request(&mut s).await? else { return Ok(()) };
    if state.loopback && req.header("host").is_some_and(|h| !is_local_host(h)) {
        return respond(&mut s, 403, &error("Host-Kopf passt nicht zu localhost", "invalid_request_error")).await;
    }
    if let Some(tok) = &state.token {
        let ok = req.header("authorization").and_then(|v| v.strip_prefix("Bearer ")).is_some_and(|v| same_token(v.trim(), tok));
        if !ok {
            return respond(&mut s, 401, &error("Token fehlt oder ist falsch", "authentication_error")).await;
        }
    }
    let path = req.path.split('?').next().unwrap_or("");
    match (req.method.as_str(), path) {
        ("GET", "/health") => respond(&mut s, 200, &json!({"status": "ok"})).await,
        ("GET", "/v1/models") => {
            let list = state.engine.list().await;
            let data: Vec<Value> = list
                .models
                .iter()
                .map(|m| json!({"id": m.full_name(), "object": "model", "created": 0, "owned_by": m.backend}))
                .collect();
            respond(&mut s, 200, &json!({"object": "list", "data": data})).await
        }
        ("POST", "/v1/chat/completions") => chat(&mut s, &state, &req.body).await,
        ("POST", "/v1/embeddings") => embeddings(&mut s, &state, &req.body).await,
        (_, "/v1/models" | "/v1/chat/completions" | "/v1/embeddings") => respond(&mut s, 405, &error("Methode nicht erlaubt", "invalid_request_error")).await,
        _ => respond(&mut s, 404, &error(format!("unbekannter Pfad {path}"), "invalid_request_error")).await,
    }
}

/// Liest eine OpenAI-Anfrage. `Err` ist eine Begründung für `400`.
fn parse_chat(body: &[u8], ctx: Option<u32>) -> Result<(String, ChatRequest, bool, bool), String> {
    let v: Value = serde_json::from_slice(body).map_err(|e| format!("kein gültiges JSON: {e}"))?;
    let model = v["model"].as_str().ok_or("model fehlt")?.to_string();
    if v["n"].as_u64().is_some_and(|n| n != 1) {
        return Err("n > 1 wird nicht unterstützt".into());
    }
    if v.get("tools").is_some_and(|t| t.as_array().is_some_and(|a| !a.is_empty())) {
        return Err("tools werden noch nicht unterstützt".into());
    }
    if v.get("logprobs").and_then(Value::as_bool) == Some(true) {
        return Err("logprobs werden noch nicht unterstützt".into());
    }
    match v["response_format"]["type"].as_str() {
        None | Some("text") => {}
        Some(other) => return Err(format!("response_format {other:?} wird noch nicht unterstützt")),
    }
    let stop: Vec<String> = match &v["stop"] {
        Value::Null => Vec::new(),
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a
            .iter()
            .map(|x| x.as_str().map(str::to_string).ok_or("stop muss Text oder eine Liste von Texten sein"))
            .collect::<Result<_, _>>()?,
        _ => return Err("stop muss Text oder eine Liste von Texten sein".into()),
    };
    if stop.len() > MAX_STOP {
        return Err(format!("höchstens {MAX_STOP} Stopptexte"));
    }
    let stop: Vec<String> = stop.into_iter().filter(|s| !s.is_empty()).collect();
    let msgs = v["messages"].as_array().ok_or("messages fehlt")?;
    let mut messages = Vec::new();
    for m in msgs {
        let role = match m["role"].as_str() {
            Some("system") | Some("developer") => Role::System,
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            Some(other) => return Err(format!("Rolle {other:?} wird nicht unterstützt")),
            None => return Err("Nachricht ohne role".into()),
        };
        let content = match &m["content"] {
            Value::String(s) => s.clone(),
            Value::Array(parts) => {
                let mut text = String::new();
                for p in parts {
                    match p["type"].as_str() {
                        Some("text") => text.push_str(p["text"].as_str().unwrap_or("")),
                        Some(other) => return Err(format!("Inhaltstyp {other:?} wird nicht unterstützt")),
                        None => return Err("Inhaltsteil ohne type".into()),
                    }
                }
                text
            }
            Value::Null => String::new(),
            _ => return Err("content muss Text oder eine Liste von Textteilen sein".into()),
        };
        messages.push(ChatMessage::new(role, content));
    }
    let f = |k: &str| v[k].as_f64().map(|x| x as f32);
    let max_tokens = v["max_completion_tokens"].as_u64().or_else(|| v["max_tokens"].as_u64()).map(|n| n as u32);
    let think = match v["reasoning_effort"].as_str() {
        Some("none") => Some(false),
        Some(_) => Some(true),
        None => v["chat_template_kwargs"]["enable_thinking"].as_bool(),
    };
    let stream = v["stream"].as_bool().unwrap_or(false);
    let include_usage = v["stream_options"]["include_usage"].as_bool().unwrap_or(false);
    let req = ChatRequest {
        model: String::new(),
        messages,
        sampling: Sampling { temperature: f("temperature"), top_p: f("top_p"), max_tokens, seed: v["seed"].as_u64(), stop },
        load: LoadOptions { context_length: ctx, ..Default::default() },
        think,
    };
    Ok((model, req, stream, include_usage))
}

async fn chat(s: &mut TcpStream, state: &State, body: &[u8]) -> Result<()> {
    let (name, mut req, stream, include_usage) = match parse_chat(body, state.ctx) {
        Ok(x) => x,
        Err(e) => return respond(s, 400, &error(e, "invalid_request_error")).await,
    };
    let model = match state.engine.resolve(&name).await {
        Ok(m) => m,
        Err(e) => return respond(s, 404, &error(e, "model_not_found")).await,
    };
    req.model = model.id.clone();
    let id = format!("chatcmpl-{}", SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let model_name = model.full_name();
    let events = state.engine.chat(&model, req);
    tokio::pin!(events);

    if stream {
        s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n").await?;
        let chunk = |delta: Value, finish: Option<&str>| {
            json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
        };
        let mut sent_role = false;
        while let Some(ev) = events.next().await {
            let out = match ev {
                Event::Delta { text } => Some(json!({"content": text})),
                Event::Reasoning { text } => Some(json!({"reasoning_content": text})),
                Event::Heartbeat => {
                    // SSE-Kommentar: hält Proxys und Clients wach.
                    s.write_all(b": rechnet noch\n\n").await?;
                    None
                }
                Event::Done { metrics } => {
                    let finish = match metrics.stop_reason.get().map(String::as_str) {
                        Some("length") | Some("context_full") => "length",
                        _ => "stop",
                    };
                    sse(s, &chunk(json!({}), Some(finish))).await?;
                    if include_usage {
                        let p = metrics.prompt_tokens.get().copied().unwrap_or(0);
                        let c = metrics.completion_tokens.get().copied().unwrap_or(0);
                        let usage = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                            "choices": [], "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}});
                        sse(s, &usage).await?;
                    }
                    break;
                }
                Event::Error { message } => {
                    sse(s, &error(message, "server_error")).await?;
                    break;
                }
                Event::Status { .. } => None,
            };
            if let Some(mut delta) = out {
                if !sent_role {
                    delta["role"] = json!("assistant");
                    sent_role = true;
                }
                // Bricht der Client ab, endet hier auch die Rechnung.
                if sse(s, &chunk(delta, None)).await.is_err() {
                    return Ok(());
                }
            }
        }
        s.write_all(b"data: [DONE]\n\n").await?;
        s.flush().await?;
        return Ok(());
    }

    let mut content = String::new();
    let mut reasoning = String::new();
    // Nebenher auf die Verbindung achten: Legt der Client auf, endet hier
    // der Ereignisstrom und damit die Rechnung.
    let mut probe = [0u8; 1];
    let mut watch = true;
    loop {
        let ev = tokio::select! {
            ev = events.next() => ev,
            r = s.read(&mut probe), if watch => {
                match r {
                    Ok(0) | Err(_) => return Ok(()),
                    // Weitere Daten des Clients: nicht mehr lauschen, weiterrechnen.
                    Ok(_) => watch = false,
                }
                continue;
            }
        };
        let Some(ev) = ev else { break };
        match ev {
            Event::Delta { text } => content.push_str(&text),
            Event::Reasoning { text } => reasoning.push_str(&text),
            Event::Done { metrics } => {
                let finish = match metrics.stop_reason.get().map(String::as_str) {
                    Some("length") | Some("context_full") => "length",
                    _ => "stop",
                };
                let p = metrics.prompt_tokens.get().copied().unwrap_or(0);
                let c = metrics.completion_tokens.get().copied().unwrap_or(0);
                let mut msg = json!({"role": "assistant", "content": content});
                if !reasoning.is_empty() {
                    msg["reasoning_content"] = json!(reasoning);
                }
                let body = json!({"id": id, "object": "chat.completion", "created": created, "model": model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}});
                return respond(s, 200, &body).await;
            }
            Event::Error { message } => return respond(s, 500, &error(message, "server_error")).await,
            _ => {}
        }
    }
    respond(s, 500, &error("Antwortstrom endete ohne Abschluss", "server_error")).await
}

/// Ausgabeformat der Vektoren.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Encoding {
    Float,
    /// f32 Little Endian, Base64 (wie bei OpenAI).
    Base64,
}

/// Liest eine Embedding-Anfrage. `Err` ist eine Begründung für `400`.
fn parse_embeddings(body: &[u8], ctx: Option<u32>) -> Result<(String, EmbedRequest, Encoding), String> {
    let v: Value = serde_json::from_slice(body).map_err(|e| format!("kein gültiges JSON: {e}"))?;
    let model = v["model"].as_str().ok_or("model fehlt")?.to_string();
    let not_text = "input muss Text oder eine Liste von Texten sein; Token-Listen werden nicht unterstützt";
    let input: Vec<String> = match &v["input"] {
        Value::Null => return Err("input fehlt".into()),
        Value::String(s) => vec![s.clone()],
        Value::Array(a) => a.iter().map(|x| x.as_str().map(str::to_string).ok_or(not_text)).collect::<Result<_, _>>()?,
        _ => return Err(not_text.into()),
    };
    if input.is_empty() {
        return Err("input ist leer".into());
    }
    if input.iter().any(String::is_empty) {
        return Err("input enthält einen leeren Text".into());
    }
    if input.len() > llmc_engine::MAX_EMBED_INPUTS {
        return Err(format!("höchstens {} Texte je Anfrage", llmc_engine::MAX_EMBED_INPUTS));
    }
    let encoding = match v["encoding_format"].as_str() {
        None | Some("float") => Encoding::Float,
        Some("base64") => Encoding::Base64,
        Some(other) => return Err(format!("encoding_format {other:?} wird nicht unterstützt (float oder base64)")),
    };
    if !v["encoding_format"].is_null() && !v["encoding_format"].is_string() {
        return Err("encoding_format muss Text sein".into());
    }
    // Würde das Ergebnis ändern (gekürzte Vektoren): lieber ablehnen.
    if !v["dimensions"].is_null() {
        return Err("dimensions wird nicht unterstützt; die Breite gibt das Modell vor".into());
    }
    let req = EmbedRequest { model: String::new(), input, load: LoadOptions { context_length: ctx, ..Default::default() } };
    Ok((model, req, encoding))
}

/// Base64 (Standardalphabet, mit Auffüllung).
fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    out
}

/// Antwort im OpenAI-Format.
fn embeddings_body(model: &str, e: &Embeddings, encoding: Encoding) -> Value {
    let data: Vec<Value> = e
        .vectors
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let embedding = match encoding {
                Encoding::Float => json!(v),
                Encoding::Base64 => json!(base64(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())),
            };
            json!({"object": "embedding", "index": i, "embedding": embedding})
        })
        .collect();
    let p = e.metrics.prompt_tokens.get().copied().unwrap_or(0);
    json!({"object": "list", "data": data, "model": model, "usage": {"prompt_tokens": p, "total_tokens": p}})
}

async fn embeddings(s: &mut TcpStream, state: &State, body: &[u8]) -> Result<()> {
    let (name, req, encoding) = match parse_embeddings(body, state.ctx) {
        Ok(x) => x,
        Err(e) => return respond(s, 400, &error(e, "invalid_request_error")).await,
    };
    let model = match state.engine.resolve(&name).await {
        Ok(m) => m,
        Err(e) => return respond(s, 404, &error(e, "model_not_found")).await,
    };
    match state.engine.embed(&model, req).await {
        Ok(e) => respond(s, 200, &embeddings_body(&model.full_name(), &e, encoding)).await,
        Err(EmbedError::Unsupported(m)) => respond(s, 400, &error(m, "invalid_request_error")).await,
        Err(EmbedError::Failed(m)) => respond(s, 500, &error(m, "server_error")).await,
    }
}

async fn sse(s: &mut TcpStream, v: &Value) -> Result<()> {
    s.write_all(format!("data: {v}\n\n").as_bytes()).await?;
    s.flush().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{base64, embeddings_body, is_local_host, parse_chat, parse_embeddings, same_token, Encoding};
    use llmc_core::Fact;
    use llmc_engine::{EmbedMetrics, Embeddings};

    #[test]
    fn host_header_must_be_local() {
        for ok in ["localhost", "localhost:11500", "LOCALHOST:1", "127.0.0.1", "127.0.0.1:11500", "[::1]", "[::1]:11500", "127.1.2.3:80"] {
            assert!(is_local_host(ok), "{ok}");
        }
        for bad in ["evil.example", "evil.example:11500", "localhost.evil.example", "192.168.1.5:11500", "", "[2001:db8::1]:80"] {
            assert!(!is_local_host(bad), "{bad}");
        }
    }

    #[test]
    fn token_comparison() {
        assert!(same_token("geheim", "geheim"));
        assert!(!same_token("geheim", "geheim2"));
        assert!(!same_token("", "geheim"));
        assert!(!same_token("Geheim", "geheim"));
    }

    #[test]
    fn stop_and_response_format() {
        let base = |extra: &str| format!(r#"{{"model":"m","messages":[]{extra}}}"#);
        let (_, r, _, _) = parse_chat(base(r#","stop":"\nUser:""#).as_bytes(), None).unwrap();
        assert_eq!(r.sampling.stop, vec!["\nUser:".to_string()]);
        let (_, r, _, _) = parse_chat(base(r#","stop":["a","","b"],"response_format":{"type":"text"}"#).as_bytes(), None).unwrap();
        assert_eq!(r.sampling.stop, vec!["a".to_string(), "b".to_string()]);
        assert!(parse_chat(base(r#","stop":[1]"#).as_bytes(), None).is_err());
        assert!(parse_chat(base(r#","response_format":{"type":"json_object"}"#).as_bytes(), None).unwrap_err().contains("json_object"));
    }

    #[test]
    fn embedding_requests() {
        let (m, r, enc) = parse_embeddings(br#"{"model":"llmcraft/e","input":"Hallo"}"#, Some(2048)).unwrap();
        assert_eq!((m.as_str(), r.input.clone(), enc), ("llmcraft/e", vec!["Hallo".to_string()], Encoding::Float));
        assert_eq!(r.load.context_length, Some(2048));
        let (_, r, enc) =
            parse_embeddings(br#"{"model":"m","input":["a","b"],"encoding_format":"base64","user":"x"}"#, None).unwrap();
        assert_eq!((r.input.len(), enc), (2, Encoding::Base64));
        for (body, why) in [
            (r#"{"input":"a"}"#, "model fehlt"),
            (r#"{"model":"m"}"#, "input fehlt"),
            (r#"{"model":"m","input":[]}"#, "leer"),
            (r#"{"model":"m","input":["a",""]}"#, "leeren Text"),
            (r#"{"model":"m","input":[1,2,3]}"#, "Token-Listen"),
            (r#"{"model":"m","input":[[1,2]]}"#, "Token-Listen"),
            (r#"{"model":"m","input":"a","encoding_format":"int8"}"#, "int8"),
            (r#"{"model":"m","input":"a","dimensions":64}"#, "dimensions"),
        ] {
            let e = parse_embeddings(body.as_bytes(), None).unwrap_err();
            assert!(e.contains(why), "{body}: {e}");
        }
    }

    #[test]
    fn embedding_response_format() {
        let mut metrics = EmbedMetrics::unknown("x");
        metrics.prompt_tokens = Fact::known(7);
        let e = Embeddings { vectors: vec![vec![1.0, 0.0], vec![0.6, 0.8]], dimensions: 2, metrics, notes: vec![] };
        let v = embeddings_body("llmcraft/e", &e, Encoding::Float);
        assert_eq!(v["object"], "list");
        assert_eq!(v["model"], "llmcraft/e");
        assert_eq!(v["data"][1]["object"], "embedding");
        assert_eq!(v["data"][1]["index"], 1);
        assert_eq!(v["data"][1]["embedding"][1].as_f64().unwrap() as f32, 0.8);
        assert_eq!(v["usage"], serde_json::json!({"prompt_tokens": 7, "total_tokens": 7}));
        // base64: f32 Little Endian; 1.0 = 00 00 80 3F, 0.0 = 00 00 00 00.
        let b = embeddings_body("m", &e, Encoding::Base64);
        assert_eq!(b["data"][0]["embedding"], "AACAPwAAAAA=");
        // Ohne bekannte Tokenzahl: 0 statt einer erfundenen Zahl im Pflichtfeld.
        let e2 = Embeddings { metrics: EmbedMetrics::unknown("x"), ..e };
        assert_eq!(embeddings_body("m", &e2, Encoding::Float)["usage"]["prompt_tokens"], 0);
    }

    #[test]
    fn base64_matches_the_standard() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64(&[0xff, 0xfe, 0xfd]), "//79");
    }

    #[test]
    fn rejects_unsupported_and_tolerates_unknown() {
        let e = parse_chat(br#"{"model":"m","messages":[],"n":2}"#, None).unwrap_err();
        assert!(e.contains("n > 1"));
        let (m, r, stream, _) = parse_chat(
            br#"{"model":"llmcraft/x","messages":[{"role":"user","content":[{"type":"text","text":"Hi"}]}],"stream":true,"frequency_whatever":1}"#,
            Some(4096),
        )
        .unwrap();
        assert_eq!(m, "llmcraft/x");
        assert!(stream);
        assert_eq!(r.messages[0].content, "Hi");
        assert_eq!(r.load.context_length, Some(4096));
    }
}
