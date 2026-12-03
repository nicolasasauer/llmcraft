use super::*;
use llmc_core::{Event, Fact};
use std::sync::Arc;

fn mem() -> Arc<Store> {
    Arc::new(Store::open_in_memory().expect("Datenbank im Speicher"))
}

fn metrics() -> Metrics {
    let mut m = Metrics::unknown("Test");
    m.completion_tokens = Fact::known(3);
    m.tokens_per_second = Fact::known(12.5);
    m
}

/// Eigene Datei im Temp-Ordner, wird am Ende gelöscht.
struct TempDb(PathBuf);

impl TempDb {
    fn new(name: &str) -> Self {
        let p = std::env::temp_dir().join(format!("llmc-store-{name}-{}-{}.sqlite3", std::process::id(), now_ms()));
        TempDb(p)
    }
}

impl Drop for TempDb {
    fn drop(&mut self) {
        for suffix in ["", "-wal", "-shm"] {
            let mut p = self.0.clone().into_os_string();
            p.push(suffix);
            let _ = std::fs::remove_file(p);
        }
    }
}

#[test]
fn question_is_saved_before_the_answer() {
    let s = mem();
    let chat = s.create_chat("llmcraft/qwen", Some("Sei knapp.")).unwrap();
    let q = s.add_user_message(chat, "Wie hoch ist die Zugspitze?\nBitte in Metern.").unwrap();
    // Noch keine Antwort: die Frage liegt schon in der Datenbank.
    let msgs = s.messages(chat).unwrap();
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0].id, q);
    assert_eq!(msgs[0].role, Role::User);
    assert_eq!(msgs[0].status, Status::Complete);
    assert_eq!(s.chat(chat).unwrap().unwrap().title, "Wie hoch ist die Zugspitze?");

    let a = s.begin_answer(chat, q, "llmcraft/qwen", &RequestSettings::default()).unwrap();
    let msgs = s.messages(chat).unwrap();
    assert_eq!(msgs[1].id, a);
    assert_eq!(msgs[1].parent_id, Some(q));
    assert_eq!(msgs[1].status, Status::Streaming);
    assert_eq!(msgs[1].content, "");

    let hist = s.prompt_history(chat).unwrap();
    assert_eq!(hist.len(), 2);
    assert_eq!(hist[0].role, Role::System);
    assert_eq!(hist[1].role, Role::User);
}

#[test]
fn writer_flushes_while_streaming_and_keeps_reasoning_apart() {
    let s = mem();
    let chat = s.create_chat("m", None).unwrap();
    let q = s.add_user_message(chat, "Hallo").unwrap();
    let a = s.begin_answer(chat, q, "m", &RequestSettings::default()).unwrap();
    let mut w = AnswerWriter::with_interval(s.clone(), a, Duration::ZERO);

    w.on_event(&Event::Reasoning { text: "Erst überlegen. ".into() });
    w.on_event(&Event::Delta { text: "Hal".into() });
    // Mitten im Stream steht der bisherige Stand schon in der Datenbank.
    let m = s.message(a).unwrap().unwrap();
    assert_eq!(m.status, Status::Streaming);
    assert_eq!(m.content, "Hal");
    assert_eq!(m.reasoning, "Erst überlegen. ");

    w.on_event(&Event::Delta { text: "lo!".into() });
    w.on_event(&Event::Done { metrics: metrics() });
    assert!(w.is_closed());
    let m = s.message(a).unwrap().unwrap();
    assert_eq!(m.status, Status::Complete);
    assert_eq!(m.content, "Hallo!");
    assert_eq!(m.reasoning, "Erst überlegen. ");
    let mm = m.metrics.expect("Messwerte gespeichert");
    assert_eq!(mm.completion_tokens.get(), Some(&3));
    assert!(!mm.load_ms.is_known(), "unbekannte Werte bleiben unbekannt, keine 0");

    // Denkschritte gehören nicht in den nächsten Prompt.
    let hist = s.prompt_history(chat).unwrap();
    assert_eq!(hist.len(), 2);
    assert_eq!(hist[1].content, "Hallo!");
}

#[test]
fn writer_throttles_to_the_interval() {
    let s = mem();
    let chat = s.create_chat("m", None).unwrap();
    let q = s.add_user_message(chat, "x").unwrap();
    let a = s.begin_answer(chat, q, "m", &RequestSettings::default()).unwrap();
    let mut w = AnswerWriter::with_interval(s.clone(), a, Duration::from_secs(3600));
    w.on_event(&Event::Delta { text: "noch nicht".into() });
    assert_eq!(s.message(a).unwrap().unwrap().content, "");
    w.flush();
    assert_eq!(s.message(a).unwrap().unwrap().content, "noch nicht");
}

#[test]
fn error_is_saved_with_reason_and_partial_text() {
    let s = mem();
    let chat = s.create_chat("m", None).unwrap();
    let q = s.add_user_message(chat, "x").unwrap();
    let a = s.begin_answer(chat, q, "m", &RequestSettings::default()).unwrap();
    let mut w = AnswerWriter::with_interval(s.clone(), a, Duration::ZERO);
    w.on_event(&Event::Delta { text: "halb".into() });
    w.on_event(&Event::Error { message: "Backend nicht erreichbar".into() });
    let m = s.message(a).unwrap().unwrap();
    assert_eq!(m.status, Status::Error);
    assert_eq!(m.error.as_deref(), Some("Backend nicht erreichbar"));
    assert_eq!(m.content, "halb");
    // Die gescheiterte Frage geht nicht in den nächsten Prompt.
    let q2 = s.add_user_message(chat, "zweiter Versuch").unwrap();
    let hist = s.prompt_history(chat).unwrap();
    assert_eq!(hist.len(), 1);
    assert_eq!(hist[0].content, "zweiter Versuch");
    assert_eq!(s.message(q2).unwrap().unwrap().parent_id, Some(a));
}

#[test]
fn dropped_writer_marks_cancelled() {
    let s = mem();
    let chat = s.create_chat("m", None).unwrap();
    let q = s.add_user_message(chat, "x").unwrap();
    let a = s.begin_answer(chat, q, "m", &RequestSettings::default()).unwrap();
    {
        let mut w = AnswerWriter::with_interval(s.clone(), a, Duration::from_secs(3600));
        w.on_event(&Event::Delta { text: "bis hier".into() });
    }
    let m = s.message(a).unwrap().unwrap();
    assert_eq!(m.status, Status::Cancelled);
    assert_eq!(m.content, "bis hier");
}

#[test]
fn hanging_answers_become_interrupted_on_start() {
    let db = TempDb::new("interrupted");
    let (chat, a) = {
        let s = Arc::new(Store::open(&db.0).unwrap());
        let chat = s.create_chat("m", None).unwrap();
        let q = s.add_user_message(chat, "Erzähl was").unwrap();
        let a = s.begin_answer(chat, q, "m", &RequestSettings::default()).unwrap();
        let mut w = AnswerWriter::with_interval(s.clone(), a, Duration::ZERO);
        w.on_event(&Event::Reasoning { text: "hm".into() });
        w.on_event(&Event::Delta { text: "Es war einmal".into() });
        // Absturz: der Schreiber kommt nie zum Abschluss.
        std::mem::forget(w);
        (chat, a)
    };

    let s = Store::open(&db.0).unwrap();
    // Frisch fortgeschrieben: könnte ein anderer Prozess sein, bleibt unberührt.
    assert_eq!(s.recover_interrupted().unwrap(), 0);
    assert_eq!(s.message(a).unwrap().unwrap().status, Status::Streaming);

    assert_eq!(s.recover_interrupted_older_than(Duration::ZERO).unwrap(), 1);
    let m = s.message(a).unwrap().unwrap();
    assert_eq!(m.status, Status::Interrupted);
    assert_eq!(m.content, "Es war einmal", "der halbe Text bleibt");
    assert_eq!(m.reasoning, "hm");
    assert!(m.error.is_some());
    // Zweiter Lauf ändert nichts mehr.
    assert_eq!(s.recover_interrupted_older_than(Duration::ZERO).unwrap(), 0);

    // Neu generieren: die unterbrochene Antwort weicht einer neuen.
    assert!(s.delete_message(a).unwrap());
    let q = s.head(chat).unwrap().unwrap();
    assert_eq!(s.prompt_history(chat).unwrap().len(), 1);
    let a2 = s.begin_answer(chat, q, "m", &RequestSettings::default()).unwrap();
    assert_eq!(s.messages(chat).unwrap().last().unwrap().id, a2);
}

#[test]
fn late_writer_heals_a_premature_interrupt() {
    let s = mem();
    let chat = s.create_chat("m", None).unwrap();
    let q = s.add_user_message(chat, "x").unwrap();
    let a = s.begin_answer(chat, q, "m", &RequestSettings::default()).unwrap();
    let mut w = AnswerWriter::with_interval(s.clone(), a, Duration::ZERO);
    s.recover_interrupted_older_than(Duration::ZERO).unwrap();
    w.on_event(&Event::Delta { text: "weiter".into() });
    let m = s.message(a).unwrap().unwrap();
    assert_eq!(m.status, Status::Streaming);
    assert_eq!(m.error, None);
    w.done(&metrics());
}

#[test]
fn list_and_delete_chats() {
    let s = mem();
    let c1 = s.create_chat("a/1", None).unwrap();
    s.add_user_message(c1, "erster").unwrap();
    let c2 = s.create_chat("b/2", None).unwrap();
    s.add_user_message(c2, &"x".repeat(100)).unwrap();
    let list = s.list_chats().unwrap();
    assert_eq!(list.len(), 2);
    assert_eq!(list.iter().find(|c| c.id == c2).unwrap().title.chars().count(), TITLE_CHARS + 1);
    assert_eq!(list.iter().find(|c| c.id == c1).unwrap().messages, 1);

    assert!(s.delete_chat(c1).unwrap());
    assert!(!s.delete_chat(c1).unwrap());
    assert!(s.messages(c1).unwrap().is_empty());
    assert_eq!(s.list_chats().unwrap().len(), 1);
    assert!(matches!(s.add_user_message(c1, "weg"), Err(StoreError::NoChat(_))));
}

#[test]
fn conversation_continues_after_reopen() {
    let db = TempDb::new("reopen");
    let chat = {
        let s = Arc::new(Store::open(&db.0).unwrap());
        let chat = s.create_chat("m", None).unwrap();
        let q = s.add_user_message(chat, "eins").unwrap();
        let a = s.begin_answer(chat, q, "m", &RequestSettings::default()).unwrap();
        let mut w = AnswerWriter::new(s.clone(), a);
        w.on_event(&Event::Delta { text: "zwei".into() });
        w.on_event(&Event::Done { metrics: metrics() });
        chat
    };
    let s = Store::open(&db.0).unwrap();
    s.set_system_prompt(chat, Some("knapp")).unwrap();
    s.add_user_message(chat, "drei").unwrap();
    let hist: Vec<String> = s.prompt_history(chat).unwrap().into_iter().map(|m| m.content).collect();
    assert_eq!(hist, ["knapp", "eins", "zwei", "drei"]);
}

#[test]
fn tool_calls_and_results_round_trip() {
    use llmc_core::ToolCall;
    let s = mem();
    let chat = s.create_chat("m", None).unwrap();
    let q = s.add_user_message(chat, "Wie spät ist es?").unwrap();
    let a = s.begin_answer(chat, q, "m", &RequestSettings::default()).unwrap();
    let call = ToolCall { id: "c1".into(), name: "uhrzeit".into(), arguments: r#"{"zone":"Europe/Berlin"}"#.into() };
    let mut w = AnswerWriter::with_interval(s.clone(), a, Duration::ZERO);
    w.on_event(&Event::ToolCall { call: call.clone() });
    // Schon während des Streams gespeichert.
    assert_eq!(s.message(a).unwrap().unwrap().tool_calls, vec![call.clone()]);
    // Ergebnisse sind eigene Nachrichten, nicht Teil der Antwort.
    w.on_event(&Event::ToolResult { call_id: "c1".into(), content: "12:00".into(), is_error: false });
    w.on_event(&Event::Done { metrics: metrics() });
    let t = s.add_tool_result(chat, "c1", "12:00", false).unwrap();
    let bad = s.add_tool_result(chat, "c2", "Zeitzone unbekannt", true).unwrap();

    let msgs = s.messages(chat).unwrap();
    assert_eq!(msgs.len(), 4);
    assert_eq!(msgs[1].tool_calls, vec![call.clone()]);
    assert_eq!(msgs[2].id, t);
    assert_eq!(msgs[2].role, Role::Tool);
    assert_eq!(msgs[2].parent_id, Some(a));
    assert_eq!(msgs[2].tool_call_id.as_deref(), Some("c1"));
    assert_eq!(msgs[3].id, bad);
    assert_eq!(msgs[3].status, Status::Error);

    let hist = s.prompt_history(chat).unwrap();
    assert_eq!(hist.len(), 4);
    assert_eq!(hist[1].role, Role::Assistant);
    assert_eq!(hist[1].tool_calls, vec![call]);
    assert_eq!(hist[2].role, Role::Tool);
    assert_eq!(hist[2].tool_call_id.as_deref(), Some("c1"));
    assert_eq!(hist[2].content, "12:00");
    assert_eq!(hist[3].content, "Zeitzone unbekannt", "auch der Grund eines gescheiterten Tools geht ans Modell");
}

#[test]
fn request_settings_are_kept_per_answer() {
    use llmc_core::{GpuMode, LoadOptions, Sampling};
    let s = mem();
    let chat = s.create_chat("m", None).unwrap();
    let q = s.add_user_message(chat, "x").unwrap();
    let settings = RequestSettings {
        sampling: Sampling {
            temperature: Some(0.3),
            top_p: Some(0.9),
            top_k: Some(40),
            min_p: Some(0.05),
            repeat_penalty: Some(1.1),
            repeat_last_n: Some(64),
            max_tokens: Some(256),
            seed: Some(7),
            stop: vec!["###".into()],
        },
        load: LoadOptions { context_length: Some(8192), gpu: GpuMode::Max, keep_alive: Some(600) },
        think: Some(false),
    };
    let a = s.begin_answer(chat, q, "m", &settings).unwrap();
    let back = s.message(a).unwrap().unwrap().settings.expect("Einstellungen gespeichert");
    assert_eq!(serde_json::to_value(&back).unwrap(), serde_json::to_value(&settings).unwrap());
    assert_eq!(back.sampling.top_k, Some(40));
    assert_eq!(back.load.keep_alive, Some(600));
    // Fragen haben keine Einstellungen.
    assert!(s.message(q).unwrap().unwrap().settings.is_none());
}

#[test]
fn version_1_database_is_migrated() {
    let db = TempDb::new("migration");
    {
        // So hat Schema 1 die Datei hinterlassen.
        let c = rusqlite::Connection::open(&db.0).unwrap();
        c.execute_batch(SCHEMA).unwrap();
        c.pragma_update(None, "user_version", 1).unwrap();
        c.execute_batch(
            "INSERT INTO chats (id, title, model, created_at, updated_at) VALUES (1, 'alt', 'a/b', 1, 1);
             INSERT INTO messages (id, chat_id, role, content, status, created_at, updated_at)
                 VALUES (1, 1, 'user', 'Hallo', 'complete', 1, 1);
             INSERT INTO messages (id, chat_id, parent_id, role, content, status, metrics, model, created_at, updated_at)
                 VALUES (2, 1, 1, 'assistant', 'Hi', 'complete', NULL, 'a/b', 1, 1);",
        )
        .unwrap();
    }
    let s = Store::open(&db.0).unwrap();
    assert_eq!(s.schema_version().unwrap(), SCHEMA_VERSION);
    let msgs = s.messages(1).unwrap();
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs[1].content, "Hi");
    assert!(msgs[1].tool_calls.is_empty());
    assert!(msgs[1].settings.is_none());
    // Nach der Migration lässt sich mit den neuen Spalten weiterschreiben.
    let t = s.add_tool_result(1, "c1", "ok", false).unwrap();
    assert_eq!(s.message(t).unwrap().unwrap().tool_call_id.as_deref(), Some("c1"));
    drop(s);
    // Zweites Öffnen: nichts mehr zu tun.
    assert_eq!(Store::open(&db.0).unwrap().schema_version().unwrap(), SCHEMA_VERSION);
}

#[test]
fn newer_schema_is_refused() {
    let db = TempDb::new("newer");
    {
        let c = rusqlite::Connection::open(&db.0).unwrap();
        c.pragma_update(None, "user_version", SCHEMA_VERSION + 1).unwrap();
    }
    assert!(matches!(Store::open(&db.0), Err(StoreError::NewerSchema { .. })));
}
