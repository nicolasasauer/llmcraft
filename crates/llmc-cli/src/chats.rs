//! `chats`: gespeicherte Chats auflisten, zeigen und löschen.
//!
//! Fortgesetzt wird ein Chat mit `llmcraft-cli run --chat <nummer>`.

use crate::ui;
use anyhow::{anyhow, Result};
use clap::Subcommand;
use llmc_core::Role;
use llmc_store::{now_ms, ChatId, Status, Store};

#[derive(Subcommand)]
pub enum ChatsCmd {
    /// Alle Chats, zuletzt benutzte zuerst (Vorgabe)
    List,
    /// Zeigt den Verlauf eines Chats
    Show { id: ChatId },
    /// Löscht einen Chat mit allen Nachrichten
    Delete { id: ChatId },
}

pub fn run(cmd: Option<ChatsCmd>, json: bool) -> Result<i32> {
    let store = Store::open_default()?;
    let recovered = store.recover_interrupted()?;
    if recovered > 0 && !json {
        eprintln!("{}", ui::yellow(&format!("{recovered} hängengebliebene Antwort(en) als unterbrochen markiert.")));
    }
    match cmd.unwrap_or(ChatsCmd::List) {
        ChatsCmd::List => list(&store, json),
        ChatsCmd::Show { id } => show(&store, id, json),
        ChatsCmd::Delete { id } => {
            if !store.delete_chat(id)? {
                return Err(anyhow!("Chat {id} gibt es nicht"));
            }
            if json {
                ui::print_json(&serde_json::json!({ "deleted": id }))?;
            } else {
                ui::ok(&format!("Chat {id} gelöscht"));
            }
            Ok(0)
        }
    }
}

fn list(store: &Store, json: bool) -> Result<i32> {
    let chats = store.list_chats()?;
    if json {
        ui::print_json(&chats)?;
        return Ok(0);
    }
    if chats.is_empty() {
        println!("Keine gespeicherten Chats. Neuer Chat: llmcraft-cli run <modell> --chat neu");
        return Ok(0);
    }
    let now = now_ms();
    let rows: Vec<Vec<String>> = chats
        .iter()
        .map(|c| {
            vec![
                c.id.to_string(),
                ago(now - c.updated_at),
                c.messages.to_string(),
                c.model.clone(),
                if c.title.is_empty() { ui::dim("(leer)") } else { c.title.clone() },
            ]
        })
        .collect();
    ui::table(&["Nr.", "zuletzt", "Nachr.", "Modell", "Titel"], &rows);
    println!("{}", ui::dim(&format!("Datei: {}", Store::default_path().display())));
    Ok(0)
}

fn show(store: &Store, id: ChatId, json: bool) -> Result<i32> {
    let chat = store.chat(id)?.ok_or_else(|| anyhow!("Chat {id} gibt es nicht"))?;
    let msgs = store.messages(id)?;
    if json {
        ui::print_json(&serde_json::json!({ "chat": chat, "messages": msgs }))?;
        return Ok(0);
    }
    println!("{} {}", ui::bold(&format!("Chat {id}:")), chat.title);
    println!("{}", ui::dim(&format!("Modell {}", chat.model)));
    if let Some(s) = &chat.system_prompt {
        println!("{}", ui::dim(&format!("System: {s}")));
    }
    for m in &msgs {
        println!();
        let who = match m.role {
            Role::User => "Du",
            Role::Assistant => "Modell",
            Role::System => "System",
            Role::Tool => "Tool",
        };
        let state = match m.status {
            Status::Complete => String::new(),
            s => format!(" [{}]", s.label()),
        };
        println!("{}", ui::bold(&format!("{who}{state}")));
        if !m.reasoning.is_empty() {
            println!("{}", ui::dim(&format!("[denkt] {}", m.reasoning.trim())));
        }
        if let Some(id) = &m.tool_call_id {
            println!("{}", ui::dim(&format!("Ergebnis zu Aufruf {id}")));
        }
        if !m.content.is_empty() {
            println!("{}", m.content);
        }
        for c in &m.tool_calls {
            println!("{}", ui::dim(&format!("ruft Tool {} auf: {}", c.name, c.arguments)));
        }
        if let Some(e) = &m.error {
            let line = format!("{}: {e}", m.status.label());
            println!("{}", if m.status == Status::Interrupted { ui::yellow(&line) } else { ui::red(&line) });
        }
    }
    Ok(0)
}

/// Grobe Zeitangabe ohne Zeitzone.
fn ago(ms: i64) -> String {
    let s = (ms / 1000).max(0);
    match s {
        0..60 => "gerade eben".into(),
        60..3600 => format!("vor {} min", s / 60),
        3600..86400 => format!("vor {} h", s / 3600),
        _ => match s / 86400 {
            1 => "vor 1 Tag".into(),
            d => format!("vor {d} Tagen"),
        },
    }
}
