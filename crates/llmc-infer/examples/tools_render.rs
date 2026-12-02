//! Baut einen festen Verlauf mit Tools und einem Aufruf samt Ergebnis (zum
//! Vergleich mit der Jinja-Vorlage, siehe `tests/tools/tools_render.py`).
//! Aufruf: `tools_render <vorlage.jinja> [nosys]`
use llmc_infer::{CallMsg, ChatTemplate, Msg, Role, Tool};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = std::fs::read_to_string(&a[1]).unwrap();
    let with_sys = a.get(2).map(String::as_str) != Some("nosys");
    let c = ChatTemplate::detect(Some(&t), |_| false);
    let tools = [Tool {
        name: "wetter".into(),
        description: Some("Aktuelles Wetter an einem Ort".into()),
        parameters: serde_json::json!({"type": "object", "properties": {"ort": {"type": "string", "description": "Stadt"}}, "required": ["ort"]}),
    }];
    let calls = [CallMsg { name: "wetter".into(), arguments: r#"{"ort": "Bonn"}"#.into() }];
    let mut msgs = vec![];
    if with_sys {
        msgs.push(Msg::new(Role::System, "Du bist hilfreich."));
    }
    msgs.extend([
        Msg::new(Role::User, "Wie ist das Wetter in Bonn?"),
        Msg { role: Role::Assistant, content: "", tool_calls: &calls },
        Msg::new(Role::Tool, "12 Grad, trocken"),
    ]);
    match c.render_tools(&msgs, None, &tools) {
        Ok(p) => print!("{}", p.parts.iter().map(|(t, _)| t.as_str()).collect::<String>()),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    }
}
