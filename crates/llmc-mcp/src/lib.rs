//! LLM Craft as an MCP server over stdio, started with `llmcraft-cli mcp`.
//!
//! The same shape as the other Crafts (DeckCraft, SolidCraft): `list_commands`,
//! `run_command` and `batch` reach the command registry, and `chat` is a direct
//! way to the most common task. `craft-mcp-server` from the suite's craft-libs
//! speaks the protocol.
//!
//! An agent's file access is confined to roots: the server does not start
//! without `--automation-read-root` and `--automation-write-root`, and every
//! path a command reads or writes is checked against them
//! (`craft_mcp::roots`).
//!
//! stdout belongs to the protocol; messages go to stderr.

use craft_mcp::roots::{Access, Roots};
use craft_mcp_server::{self as mcp, Effect, Info, Options, Server, Tools};
use llmc_commands::{CmdError, Ctx, ErrorKind, PathPolicy, Registry, Step};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Longest request line: generous, for long histories in `chat`.
const MAX_LINE: usize = 8 << 20;

/// The roots as the command registry's path policy.
struct RootPolicy(Roots);

impl PathPolicy for RootPolicy {
    fn read(&self, path: &Path) -> Result<PathBuf, String> {
        self.0.check(path, Access::Read).map_err(|e| e.to_string())
    }

    fn write(&self, path: &Path) -> Result<PathBuf, String> {
        self.0.check(path, Access::Write).map_err(|e| e.to_string())
    }
}

/// The roots an agent may read from and write to. Both kinds are required and
/// every folder must exist.
pub fn roots(read: &[PathBuf], write: &[PathBuf]) -> Result<Roots, String> {
    Roots::required(read, write).map_err(|e| e.to_string())
}

struct LlmTools {
    rt: tokio::runtime::Runtime,
    ctx: Ctx,
    registry: Registry,
    roots: String,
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
                needle
                    .as_deref()
                    .is_none_or(|n| s.id.to_lowercase().contains(n) || s.title.to_lowercase().contains(n) || s.description.to_lowercase().contains(n))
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
        format!(
            "LLM Craft manages local language models (its own engine; optionally llama.cpp, Ollama, LM Studio) and lets them answer. \
             Nothing leaves the computer except requests to Hugging Face made by hub.* and model.* commands.\n\
             Start with `chat` and a model from `run_command {{\"command\":\"models.list\"}}`. \
             Every action is a command: `list_commands` names ids, parameter schemas and effects, `run_command` runs one, \
             `batch` runs several in order (it stops at the first failure and undoes nothing). \
             `app.doctor` says which backend is missing and how to set it up.\n\
             Uncertain values come as a Fact {{value, certainty, note}}: a null value means unknown, not 0. \
             Reasoning comes apart from the answer and does not belong in the next prompt.\n\
             File access is confined to the {}; a path outside them is refused with `denied`.",
            self.roots
        )
    }

    fn list(&mut self) -> Vec<Value> {
        let chat_schema = self.registry.get("chat.send").map(|c| c.spec().params).unwrap_or_else(|| json!({"type": "object"}));
        vec![
            mcp::tool(
                "list_commands",
                "List commands",
                "Every command of LLM Craft with its id, description, parameter schema and effect (read, network, load, files).",
                mcp::object(json!({"filter": mcp::string("Only commands whose id, title or description contains this")}), &[]),
                Effect::ReadOnly,
            ),
            mcp::tool(
                "run_command",
                "Run a command",
                "Runs a command from list_commands. args must match the command's parameter schema.",
                mcp::object(
                    json!({
                        "command": mcp::string("Command id, e.g. models.list"),
                        "args": {"type": "object", "description": "The command's parameters"},
                    }),
                    &["command"],
                ),
                // Depending on the command, up to files; tell clients nothing more harmless.
                Effect::Files,
            ),
            mcp::tool(
                "batch",
                "Run several commands",
                "Runs commands in order and stops at the first failure. Steps that already ran stay done.",
                mcp::object(
                    json!({
                        "steps": {
                            "type": "array",
                            "description": "The steps, in order",
                            "items": mcp::object(json!({
                                "command": mcp::string("Command id"),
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
                "Ask a local model",
                "Lets a local model answer (the same as run_command chat.send). Loads it if needed.",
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
                    return err(&CmdError::new(ErrorKind::InvalidArgs, "command is missing"));
                };
                self.run(id, args.get("args").cloned().unwrap_or(Value::Null))
            }
            "batch" => self.batch(args.get("steps").unwrap_or(&Value::Null)),
            "chat" => self.run("chat.send", args.clone()),
            other => err(&CmdError::new(ErrorKind::NotFound, format!("unknown tool {other:?}"))),
        }
    }
}

/// Serves MCP on stdin and stdout until the client closes the stream, with
/// file access confined to `roots`. Returns the process exit code.
pub fn serve(roots: Roots) -> i32 {
    let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("llmcraft-cli mcp: the runtime could not start: {e}");
            return 1;
        }
    };
    let describe = roots.describe();
    // The context is built inside the runtime: the engine's backends spawn tasks.
    let ctx = rt.block_on(async { Ctx::with_defaults() }).with_policy(Arc::new(RootPolicy(roots)));
    let tools = LlmTools { rt, ctx, registry: Registry::with_defaults(), roots: describe };
    let info = Info { name: "llmcraft", title: "LLM Craft", version: env!("CARGO_PKG_VERSION"), max_line: MAX_LINE };
    let options = Options { website_url: Some(env!("CARGO_PKG_REPOSITORY").into()), tool_errors_as_results: true, ..Options::default() };
    let mut server = Server::new(info, tools).with_options(options);

    let served = server.serve(std::io::stdin().lock(), std::io::stdout().lock());

    // Free loaded models and stop any llama-server that was started.
    let t = server.tools();
    t.rt.block_on(t.ctx.engine.shutdown());
    match served {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("llmcraft-cli mcp: {e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_kinds_of_root_are_required() {
        let dir = tempfile::tempdir().unwrap();
        let one = [dir.path().to_path_buf()];
        assert!(roots(&one, &[]).is_err());
        assert!(roots(&[], &one).is_err());
        assert!(roots(&one, &one).is_ok());
    }

    #[test]
    fn a_path_outside_the_roots_is_refused_and_a_new_file_inside_is_allowed() {
        let inside = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let root = [inside.path().to_path_buf()];
        let policy = RootPolicy(roots(&root, &root).unwrap());
        assert!(policy.write(&inside.path().join("models").join("new.gguf")).is_ok());
        assert!(policy.read(&outside.path().join("model.gguf")).is_err());
        assert!(policy.write(&inside.path().join("..").join("escape.gguf")).is_err());
    }
}
