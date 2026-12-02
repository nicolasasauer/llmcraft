//! `llmcraft-mcp`: LLM Craft als MCP-Server über stdio.
//!
//! Gleiche Form wie die anderen Crafts (DeckCraft, SolidCraft): `list_commands`,
//! `run_command` und `batch` greifen auf das Befehlsregister zu, dazu `chat`
//! als direkter Weg für die häufigste Aufgabe. Das Protokoll übernimmt
//! `craft-mcp-server` aus den craft-libs der Suite.
//!
//! stdout gehört dem Protokoll; Meldungen gehen nach stderr.

use craft_mcp_server::{self as mcp, Effect, Info, Options, Server, Tools};
use llmc_commands::{CmdError, Ctx, ErrorKind, Registry, Step};
use serde_json::{json, Value};

/// Längste Anfragezeile: großzügig für lange Verläufe in `chat`.
const MAX_LINE: usize = 8 << 20;

struct LlmTools {
    rt: tokio::runtime::Runtime,
    ctx: Ctx,
    registry: Registry,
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

    fn run(&self, id: &str, args: Value) -> Value {
        result(self.rt.block_on(self.registry.run(id, args, &self.ctx)))
    }

    fn batch(&self, steps: &Value) -> Value {
        let steps: Vec<Step> = match serde_json::from_value(steps.clone()) {
            Ok(s) => s,
            Err(e) => return err(&CmdError::new(ErrorKind::InvalidArgs, format!("steps: {e}"))),
        };
        let r = self.rt.block_on(self.registry.batch(&steps, &self.ctx));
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

fn main() {
    let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("llmcraft-mcp: Laufzeit nicht startbar: {e}");
            std::process::exit(1);
        }
    };
    let tools = LlmTools { rt, ctx: Ctx::with_defaults(), registry: Registry::with_defaults() };
    let info = Info { name: "llmcraft", title: "LLM Craft", version: env!("CARGO_PKG_VERSION"), max_line: MAX_LINE };
    let options = Options { website_url: Some(env!("CARGO_PKG_REPOSITORY").into()), tool_errors_as_results: true, ..Options::default() };
    let mut server = Server::new(info, tools).with_options(options);

    let served = server.serve(std::io::stdin().lock(), std::io::stdout().lock());

    // Geladene Modelle freigeben, gestartete llama-server beenden.
    let t = server.tools();
    t.rt.block_on(t.ctx.engine.shutdown());
    if let Err(e) = served {
        eprintln!("llmcraft-mcp: {e}");
        std::process::exit(1);
    }
}
