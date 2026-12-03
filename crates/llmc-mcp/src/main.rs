//! `llmcraft-mcp`: LLM Craft als MCP-Server über stdio.
//!
//! Gleiche Form wie die anderen Crafts (DeckCraft, SolidCraft): `list_commands`,
//! `run_command` und `batch` greifen auf das Befehlsregister zu, dazu `chat`
//! als direkter Weg für die häufigste Aufgabe. Das Protokoll übernimmt
//! `craft-mcp-server` aus den craft-libs der Suite.
//!
//! stdout gehört dem Protokoll; Meldungen gehen nach stderr.
//!
//! Fortschritt: Schickt der Client bei `tools/call` ein `_meta.progressToken`
//! mit, gehen die Meldungen des Befehls ([`Progress`]) während des Aufrufs als
//! `notifications/progress` an ihn (übertragene Bytes bei `models.pull`,
//! Phasen und erzeugter Text bei `chat.send`). `craft-mcp-server` kennt keinen
//! Fortschritt; deshalb liest dieser Server die Zeilen selbst
//! ([`mcp::read_message`]) und schreibt Antworten und Meldungen über dieselbe
//! gesperrte Ausgabe.
//!
//! Abbruch: Ein eigener Faden liest die Eingabe, auch während ein Aufruf
//! läuft. `notifications/cancelled` mit der `requestId` des laufenden
//! `tools/call` löst dessen [`CancellationToken`] aus; gilt sie einer Anfrage,
//! die noch wartet, wird diese gar nicht erst ausgeführt. Wie MCP es verlangt,
//! bekommt eine abgebrochene Anfrage keine Antwort. Schließt der Client die
//! Eingabe, wird der laufende Aufruf ebenfalls abgebrochen. Ein abgebrochener
//! `models.pull` lässt seine `.part`-Datei liegen und setzt beim nächsten Mal fort.

use craft_mcp_server::{self as mcp, Effect, Incoming, Info, Options, Server, Tools};
use llmc_commands::{CancellationToken, CmdError, Ctx, ErrorKind, Progress, Registry, Step};
use llmc_core::Event;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::io::Write;
use std::sync::{Arc, Mutex};
use tokio::sync::mpsc;

/// Längste Anfragezeile: großzügig für lange Verläufe in `chat`.
const MAX_LINE: usize = 8 << 20;

/// Bei `chat.send` nur jedes so vielte Textstück melden.
const CHAT_STEP: u64 = 16;

/// Gemeinsame Ausgabe für Antworten und Fortschrittsmeldungen.
type Out = Arc<Mutex<dyn Write + Send>>;

/// Schreibt eine JSON-Zeile; Schreibfehler zeigen sich spätestens bei der Antwort.
fn write_line(out: &Out, line: &str) -> std::io::Result<()> {
    let mut o = out.lock().unwrap_or_else(|e| e.into_inner());
    o.write_all(line.as_bytes())?;
    o.write_all(b"\n")?;
    o.flush()
}

struct LlmTools {
    rt: tokio::runtime::Runtime,
    ctx: Ctx,
    registry: Registry,
    out: Out,
    /// `progressToken` des laufenden `tools/call`, falls der Client einen mitgab.
    progress_token: Option<Value>,
    /// Bricht den laufenden `tools/call` ab; je Aufruf neu.
    cancel: CancellationToken,
}

/// Was der Server vor dem Ausführen über eine `tools/call`-Anfrage wissen muss.
#[derive(Debug, PartialEq)]
struct Call {
    /// `id` als JSON-Text, damit `1` und `"1"` verschieden bleiben.
    id: String,
    progress_token: Option<Value>,
}

/// Eine `tools/call`-Anfrage mit `id` (Zeichenkette oder Zahl), sonst `None`.
fn peek_call(line: &str) -> Option<Call> {
    if !line.contains("tools/call") {
        return None;
    }
    let msg: Value = serde_json::from_str(line).ok()?;
    if msg.get("method").and_then(Value::as_str) != Some("tools/call") {
        return None;
    }
    let id = msg.get("id").filter(|i| i.is_string() || i.is_number())?.to_string();
    let progress_token = msg
        .get("params")
        .and_then(|p| p.get("_meta"))
        .and_then(|m| m.get("progressToken"))
        .filter(|t| t.is_string() || t.is_number())
        .cloned();
    Some(Call { id, progress_token })
}

/// `params.requestId` einer `notifications/cancelled`, als JSON-Text.
fn cancelled_request(line: &str) -> Option<String> {
    if !line.contains("notifications/cancelled") {
        return None;
    }
    let msg: Value = serde_json::from_str(line).ok()?;
    if msg.get("method").and_then(Value::as_str) != Some("notifications/cancelled") || msg.get("id").is_some() {
        return None;
    }
    let id = msg.get("params")?.get("requestId")?;
    (id.is_string() || id.is_number()).then(|| id.to_string())
}

/// Höchstzahl gemerkter Abbrüche für Anfragen, die noch nicht liefen.
const MAX_PENDING_CANCELS: usize = 1024;

/// Welche Anfrage läuft und welche abgebrochen wurden, bevor sie liefen.
/// Geteilt zwischen dem Lesefaden und der Ausführung.
#[derive(Default)]
struct Cancels {
    running: Option<(String, CancellationToken)>,
    pending: HashSet<String>,
}

impl Cancels {
    /// Abbruch für Anfrage `id`: läuft sie, sofort; sonst beim Start.
    fn cancel(&mut self, id: String) {
        match &self.running {
            Some((r, token)) if *r == id => token.cancel(),
            _ => {
                if self.pending.len() >= MAX_PENDING_CANCELS {
                    self.pending.clear();
                }
                self.pending.insert(id);
            }
        }
    }

    /// Beginnt Anfrage `id`; `None`, wenn sie schon abgebrochen wurde.
    fn start(&mut self, id: &str) -> Option<CancellationToken> {
        if self.pending.remove(id) {
            return None;
        }
        let token = CancellationToken::new();
        self.running = Some((id.to_string(), token.clone()));
        Some(token)
    }

    fn finish(&mut self) {
        self.running = None;
    }

    /// Der Client ist weg: den laufenden Aufruf abbrechen.
    fn cancel_running(&mut self) {
        if let Some((_, token)) = &self.running {
            token.cancel();
        }
    }
}

fn lock(c: &Mutex<Cancels>) -> std::sync::MutexGuard<'_, Cancels> {
    c.lock().unwrap_or_else(|e| e.into_inner())
}

/// Macht aus [`Progress`] die Werte einer MCP-Fortschrittsmeldung. MCP verlangt,
/// dass `progress` mit jeder Meldung wächst; beginnt in einem `batch` ein
/// zweiter Download wieder bei 0, zählt er auf dem bisherigen Stand weiter.
#[derive(Default)]
struct ProgressMap {
    last: f64,
    last_raw: f64,
    base: f64,
    chunks: u64,
}

struct Note {
    progress: f64,
    total: Option<f64>,
    message: Option<String>,
}

impl ProgressMap {
    /// Ein Stand `raw` von `total` (Bytes, Bench-Schritte). Fällt `raw` zurück,
    /// beginnt ein neuer Abschnitt auf dem bisherigen Stand.
    fn counted(&mut self, raw: f64, total: Option<f64>, message: Option<String>) -> Option<Note> {
        if raw < self.last_raw {
            self.base = self.last;
        }
        self.last_raw = raw;
        let progress = self.base + raw;
        if progress <= self.last {
            return None;
        }
        Some(Note { progress, total: total.map(|t| self.base + t), message })
    }

    fn map(&mut self, p: Progress) -> Option<Note> {
        let note = match p {
            Progress::Bytes { done, total, note } => self.counted(done as f64, total.value.map(|t| t as f64), note)?,
            Progress::Bench { context, run, runs, step, steps, note } => {
                let message = match run {
                    0 => format!("Kontext {context}: {note}"),
                    _ => format!("Kontext {context}, Lauf {run}/{runs}: {note}"),
                };
                self.counted(step as f64, Some(steps as f64), Some(message))?
            }
            Progress::Chat { event } => {
                let message = match event {
                    Event::Status { phase, note } => match note {
                        Some(n) => format!("{}: {n}", phase.label()),
                        None => phase.label().to_string(),
                    },
                    Event::Delta { .. } | Event::Reasoning { .. } => {
                        self.chunks += 1;
                        if self.chunks % CHAT_STEP != 0 {
                            return None;
                        }
                        format!("{} Textstücke erzeugt", self.chunks)
                    }
                    Event::Heartbeat => "rechnet noch".into(),
                    Event::ToolCall { call } => format!("ruft Tool {} auf", call.name),
                    Event::ToolResult { is_error: false, .. } => "Tool-Ergebnis erhalten".into(),
                    Event::ToolResult { is_error: true, .. } => "Tool gescheitert".into(),
                    Event::ApprovalNeeded { call, reason } => format!("wartet auf Freigabe für {}: {reason}", call.name),
                    Event::Done { .. } | Event::Error { .. } => return None,
                };
                Note { progress: self.last + 1.0, total: None, message: Some(message) }
            }
        };
        self.last = note.progress;
        Some(note)
    }
}

fn notification(token: &Value, n: Note) -> Value {
    let mut params = json!({"progressToken": token, "progress": n.progress});
    if let Some(t) = n.total {
        params["total"] = json!(t);
    }
    if let Some(m) = n.message {
        params["message"] = json!(m);
    }
    json!({"jsonrpc": "2.0", "method": "notifications/progress", "params": params})
}

/// Gibt Fortschritt als Meldungen aus, bis der Befehl seinen Sender fallen lässt.
async fn forward(rx: Option<mpsc::UnboundedReceiver<Progress>>, token: Value, out: Out) {
    let Some(mut rx) = rx else { return };
    let mut map = ProgressMap::default();
    while let Some(p) = rx.recv().await {
        if let Some(n) = map.map(p) {
            let _ = write_line(&out, &notification(&token, n).to_string());
        }
    }
}

fn ok(v: &Value) -> Value {
    mcp::text_result(serde_json::to_string_pretty(v).unwrap_or_else(|_| v.to_string()), false)
}

fn err(e: &CmdError) -> Value {
    let kind = serde_json::to_value(e.kind).ok().and_then(|k| k.as_str().map(str::to_owned)).unwrap_or_default();
    mcp::text_result(format!("{kind}: {}", e.message), true)
}

fn result(r: Result<Value, CmdError>) -> Value {
    match r {
        Ok(v) => ok(&v),
        Err(e) => err(&e),
    }
}

impl LlmTools {
    fn list_commands(&self, filter: Option<&str>) -> Value {
        let needle = filter.map(str::to_lowercase);
        let specs: Vec<Value> = self
            .registry
            .list()
            .into_iter()
            .filter(|s| {
                needle.as_deref().is_none_or(|n| {
                    s.id.to_lowercase().contains(n) || s.title.to_lowercase().contains(n) || s.description.to_lowercase().contains(n)
                })
            })
            .map(|s| json!(s))
            .collect();
        ok(&json!(specs))
    }

    /// Kontext für einen Aufruf: mit dessen Abbruch und mit Fortschrittskanal,
    /// wenn der Client einen Token gab.
    fn call_ctx(&self) -> (Ctx, Option<mpsc::UnboundedReceiver<Progress>>, Value) {
        let ctx = self.ctx.clone().with_cancel(self.cancel.clone());
        match &self.progress_token {
            Some(t) => {
                let (tx, rx) = mpsc::unbounded_channel();
                (ctx.with_progress(tx), Some(rx), t.clone())
            }
            None => (ctx, None, Value::Null),
        }
    }

    fn run(&self, id: &str, args: Value) -> Value {
        let (ctx, rx, token) = self.call_ctx();
        let registry = &self.registry;
        let (r, ()) = self.rt.block_on(async {
            tokio::join!(
                async move {
                    let r = registry.run(id, args, &ctx).await;
                    drop(ctx); // Sender weg: forward endet, bevor die Antwort geschrieben wird.
                    r
                },
                forward(rx, token, self.out.clone())
            )
        });
        result(r)
    }

    fn batch(&self, steps: &Value) -> Value {
        let steps: Vec<Step> = match serde_json::from_value(steps.clone()) {
            Ok(s) => s,
            Err(e) => return err(&CmdError::new(ErrorKind::InvalidArgs, format!("steps: {e}"))),
        };
        let (ctx, rx, token) = self.call_ctx();
        let registry = &self.registry;
        let (r, ()) = self.rt.block_on(async {
            tokio::join!(
                async move {
                    let r = registry.batch(&steps, &ctx).await;
                    drop(ctx);
                    r
                },
                forward(rx, token, self.out.clone())
            )
        });
        let failed = r.failed.is_some();
        mcp::text_result(serde_json::to_string_pretty(&r).unwrap_or_default(), failed)
    }
}

impl Tools for LlmTools {
    fn instructions(&self) -> String {
        "LLM Craft verwaltet lokale Sprachmodelle (eigene Engine; optional llama.cpp, Ollama, LM Studio) und lässt sie antworten. \
         Nichts verlässt den Rechner, außer Anfragen an Hugging Face bei hub.*-Befehlen und bei models.info, models.fit und models.pull mit einem Repo.\n\
         Ablauf: `chat` mit einem Modell aus `run_command {\"command\":\"models.list\"}`. \
         Jede Aktion ist ein Befehl: `list_commands` nennt IDs, Parameter-Schema und Wirkung, `run_command` führt einen aus, \
         `batch` mehrere nacheinander (hält beim ersten Fehler an, nimmt nichts zurück). \
         `app.doctor` sagt, welches Backend fehlt und wie man es einrichtet.\n\
         Mit _meta.progressToken melden lange Befehle (models.pull, chat.send) Fortschritt über notifications/progress; \
         notifications/cancelled bricht einen Aufruf ab (ein abgebrochener models.pull setzt beim nächsten Mal fort).\n\
         Unsichere Werte kommen als Fact {value, certainty, note}: value null heißt unbekannt, nicht 0. \
         Denkschritte stehen in reasoning und gehören nicht in den nächsten Prompt."
            .into()
    }

    fn list(&mut self) -> Vec<Value> {
        let chat_schema = self.registry.get("chat.send").map(|c| c.spec().params).unwrap_or_else(|| json!({"type": "object"}));
        vec![
            mcp::tool(
                "list_commands",
                "Befehle auflisten",
                "Alle Befehle von LLM Craft mit ID, Beschreibung, Parameter-Schema und Wirkung (read, network, load, files).",
                mcp::object(json!({"filter": mcp::string("Nur Befehle, deren ID, Titel oder Beschreibung dies enthält")}), &[]),
                Effect::ReadOnly,
            ),
            mcp::tool(
                "run_command",
                "Befehl ausführen",
                "Führt einen Befehl aus list_commands aus. args muss zum Parameter-Schema des Befehls passen.",
                mcp::object(
                    json!({
                        "command": mcp::string("Befehls-ID, z. B. models.list"),
                        "args": {"type": "object", "description": "Parameter des Befehls"},
                    }),
                    &["command"],
                ),
                // Je nach Befehl bis hin zu Dateien; den Clients nichts Harmloseres sagen.
                Effect::Files,
            ),
            mcp::tool(
                "batch",
                "Mehrere Befehle",
                "Führt Befehle nacheinander aus und hält beim ersten Fehler an. Bereits ausgeführte Schritte bleiben bestehen.",
                mcp::object(
                    json!({
                        "steps": {
                            "type": "array",
                            "description": "Schritte in Reihenfolge",
                            "items": mcp::object(json!({
                                "command": mcp::string("Befehls-ID"),
                                "args": {"type": "object"},
                            }), &["command"]),
                        },
                    }),
                    &["steps"],
                ),
                Effect::Files,
            ),
            mcp::tool(
                "chat",
                "Lokales Modell fragen",
                "Lässt ein lokales Modell antworten (wie run_command chat.send). Lädt es bei Bedarf.",
                chat_schema,
                Effect::Edits,
            ),
        ]
    }

    fn call(&mut self, name: &str, args: &Value) -> Value {
        match name {
            "list_commands" => self.list_commands(args.get("filter").and_then(Value::as_str)),
            "run_command" => {
                let Some(id) = args.get("command").and_then(Value::as_str) else {
                    return err(&CmdError::new(ErrorKind::InvalidArgs, "command fehlt"));
                };
                self.run(id, args.get("args").cloned().unwrap_or(Value::Null))
            }
            "batch" => self.batch(args.get("steps").unwrap_or(&Value::Null)),
            "chat" => self.run("chat.send", args.clone()),
            other => err(&CmdError::new(ErrorKind::NotFound, format!("unbekanntes Werkzeug {other:?}"))),
        }
    }
}

/// Liest die Eingabe in einem eigenen Faden: Abbrüche wirken sofort, alles
/// andere geht der Reihe nach an `tx`. Endet mit der Eingabe.
fn read_input(
    mut input: impl std::io::BufRead,
    cancels: Arc<Mutex<Cancels>>,
    tx: std::sync::mpsc::Sender<std::io::Result<Incoming>>,
) {
    loop {
        let msg = match mcp::read_message(&mut input, MAX_LINE) {
            Ok(Some(Incoming::Line(line))) => {
                if let Some(id) = cancelled_request(&line) {
                    lock(&cancels).cancel(id);
                    continue;
                }
                Ok(Incoming::Line(line))
            }
            Ok(Some(refused)) => Ok(refused),
            Ok(None) => break,
            Err(e) => Err(e),
        };
        let failed = msg.is_err();
        if tx.send(msg).is_err() || failed {
            break;
        }
    }
    // Ohne Client hört niemand mehr zu.
    lock(&cancels).cancel_running();
}

/// Wie [`Server::serve`], aber mit Fortschritt und Abbruch je `tools/call`.
/// Antworten und Fortschrittsmeldungen gehen über `out`.
fn serve(server: &mut Server<LlmTools>, input: impl std::io::BufRead + Send + 'static, out: &Out) -> std::io::Result<()> {
    let cancels = Arc::new(Mutex::new(Cancels::default()));
    let (tx, rx) = std::sync::mpsc::channel();
    let reader = {
        let cancels = cancels.clone();
        std::thread::spawn(move || read_input(input, cancels, tx))
    };
    for incoming in rx {
        let reply = match incoming? {
            Incoming::Line(line) => {
                let call = peek_call(&line);
                let token = match &call {
                    Some(c) => match lock(&cancels).start(&c.id) {
                        Some(t) => Some(t),
                        None => continue, // vor dem Start abgebrochen: nicht ausführen, nicht antworten
                    },
                    None => None,
                };
                let tools = server.tools();
                tools.progress_token = call.and_then(|c| c.progress_token);
                tools.cancel = token.clone().unwrap_or_default();
                let reply = server.handle_line(&line);
                server.tools().progress_token = None;
                lock(&cancels).finish();
                if token.is_some_and(|t| t.is_cancelled()) {
                    continue; // MCP: auf abgebrochene Anfragen keine Antwort
                }
                reply
            }
            Incoming::Refused(reply) => Some(reply),
        };
        if let Some(reply) = reply {
            write_line(out, &reply)?;
        }
    }
    let _ = reader.join();
    Ok(())
}

fn new_server(rt: tokio::runtime::Runtime, out: Out) -> Server<LlmTools> {
    let tools = LlmTools {
        rt,
        ctx: Ctx::with_defaults(),
        registry: Registry::with_defaults(),
        out,
        progress_token: None,
        cancel: CancellationToken::new(),
    };
    let info = Info { name: "llmcraft", title: "LLM Craft", version: env!("CARGO_PKG_VERSION"), max_line: MAX_LINE };
    let options = Options { website_url: Some(env!("CARGO_PKG_REPOSITORY").into()), tool_errors_as_results: true, ..Options::default() };
    Server::new(info, tools).with_options(options)
}

fn main() {
    let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("llmcraft-mcp: Laufzeit nicht startbar: {e}");
            std::process::exit(1);
        }
    };
    let out: Out = Arc::new(Mutex::new(std::io::stdout()));
    let mut server = new_server(rt, out.clone());

    let served = serve(&mut server, std::io::BufReader::new(std::io::stdin()), &out);

    // Geladene Modelle freigeben, gestartete llama-server beenden.
    let t = server.tools();
    t.rt.block_on(t.ctx.engine.shutdown());
    if let Err(e) = served {
        eprintln!("llmcraft-mcp: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmc_core::{Fact, Phase};

    fn bytes(done: u64, total: u64) -> Progress {
        Progress::Bytes { done, total: Fact::known(total), note: Some("a.gguf".into()) }
    }

    fn token(line: &str) -> Option<Value> {
        peek_call(line).and_then(|c| c.progress_token)
    }

    #[test]
    fn token_only_from_tool_calls() {
        let call = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"x","_meta":{"progressToken":"t1"}}}"#;
        assert_eq!(peek_call(call), Some(Call { id: "1".into(), progress_token: Some(json!("t1")) }));
        let num = r#"{"jsonrpc":"2.0","id":"a","method":"tools/call","params":{"_meta":{"progressToken":7}}}"#;
        assert_eq!(peek_call(num), Some(Call { id: "\"a\"".into(), progress_token: Some(json!(7)) }));
        let list = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"_meta":{"progressToken":"t"}}}"#;
        assert_eq!(peek_call(list), None);
        let obj = r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"_meta":{"progressToken":{}}}}"#;
        assert_eq!(token(obj), None);
        assert_eq!(token(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call"}"#), None);
        assert_eq!(peek_call(r#"{"jsonrpc":"2.0","method":"tools/call"}"#), None, "ohne id keine Anfrage");
    }

    #[test]
    fn cancel_notifications_are_recognised() {
        let c = r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":5,"reason":"x"}}"#;
        assert_eq!(cancelled_request(c), Some("5".into()));
        let s = r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":"5"}}"#;
        assert_eq!(cancelled_request(s), Some("\"5\"".into()));
        let with_id = r#"{"jsonrpc":"2.0","id":1,"method":"notifications/cancelled","params":{"requestId":5}}"#;
        assert_eq!(cancelled_request(with_id), None);
        assert_eq!(cancelled_request(r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{}}"#), None);
    }

    #[test]
    fn cancel_hits_running_or_pending_call() {
        let mut c = Cancels::default();
        let t = c.start("1").unwrap();
        c.cancel("2".into());
        assert!(!t.is_cancelled(), "fremde id bricht nicht ab");
        c.cancel("1".into());
        assert!(t.is_cancelled());
        c.finish();
        assert!(c.start("2").is_none(), "vor dem Start abgebrochen");
        assert!(c.start("2").is_some(), "nur einmal");
        c.finish();
        let t = c.start("3").unwrap();
        c.cancel_running();
        assert!(t.is_cancelled());
    }

    /// Ausgabe, die der Test danach lesen kann.
    #[derive(Clone, Default)]
    struct Buf(Arc<Mutex<Vec<u8>>>);

    impl Write for Buf {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().write(b)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn cancelled_request_gets_no_reply_and_others_go_on() {
        let lines = [
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"0"}}}"#,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":2}}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"run_command","arguments":{"command":"app.links"}}}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"run_command","arguments":{"command":"app.links"}}}"#,
        ];
        let input = std::io::Cursor::new(lines.join("\n").into_bytes());
        let buf = Buf::default();
        let out: Out = Arc::new(Mutex::new(buf.clone()));
        let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
        let mut server = new_server(rt, out.clone());
        serve(&mut server, input, &out).unwrap();
        let text = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
        let ids: Vec<Value> = text.lines().map(|l| serde_json::from_str::<Value>(l).unwrap()["id"].clone()).collect();
        assert_eq!(ids, vec![json!(1), json!(3)]);
    }

    #[test]
    fn progress_always_grows_across_downloads() {
        let mut m = ProgressMap::default();
        let a = m.map(bytes(10, 100)).unwrap();
        assert_eq!((a.progress, a.total), (10.0, Some(100.0)));
        assert!(m.map(bytes(10, 100)).is_none(), "gleicher Stand wird nicht wiederholt");
        assert_eq!(m.map(bytes(100, 100)).unwrap().progress, 100.0);
        // Zweiter Download im selben batch beginnt bei 0.
        let b = m.map(bytes(5, 50)).unwrap();
        assert_eq!((b.progress, b.total), (105.0, Some(150.0)));
    }

    #[test]
    fn bench_steps_become_progress_with_total() {
        let mut m = ProgressMap::default();
        let bench = |step, run| Progress::Bench { context: 4096, run, runs: 3, step, steps: 8, note: "x".into() };
        let a = m.map(bench(1, 0)).unwrap();
        assert_eq!((a.progress, a.total), (1.0, Some(8.0)));
        assert_eq!(a.message.as_deref(), Some("Kontext 4096: x"));
        let b = m.map(bench(2, 1)).unwrap();
        assert_eq!(b.message.as_deref(), Some("Kontext 4096, Lauf 1/3: x"));
        assert!(b.progress > a.progress);
    }

    #[test]
    fn chat_events_are_thinned_and_counted() {
        let mut m = ProgressMap::default();
        let s = m.map(Progress::Chat { event: Event::status(Phase::Generating) }).unwrap();
        assert_eq!(s.progress, 1.0);
        let notes: Vec<Note> =
            (0..CHAT_STEP * 2).filter_map(|_| m.map(Progress::Chat { event: Event::Delta { text: "x".into() } })).collect();
        assert_eq!(notes.len(), 2);
        assert!(notes[0].progress > s.progress && notes[1].progress > notes[0].progress);
        assert!(m.map(Progress::Chat { event: Event::Error { message: "x".into() } }).is_none());
    }

    #[test]
    fn notification_has_mcp_shape() {
        let n = notification(&json!("t"), Note { progress: 3.0, total: None, message: Some("m".into()) });
        assert_eq!(n["method"], "notifications/progress");
        assert_eq!(n["params"], json!({"progressToken": "t", "progress": 3.0, "message": "m"}));
        assert!(n.get("id").is_none());
    }
}
