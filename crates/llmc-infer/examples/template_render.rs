//! Baut einen festen Beispielverlauf mit einer Vorlage (zum Vergleich mit Jinja).

// Prüfwerkzeug, kein Produktcode: ein Abbruch mit Meldung ist hier das gewünschte Verhalten.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use llmc_infer::{ChatTemplate, Msg, Role};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = std::fs::read_to_string(&a[1]).unwrap();
    let think = match a.get(2).map(String::as_str) {
        Some("off") => Some(false),
        _ => None,
    };
    let with_sys = a.get(3).map(String::as_str) != Some("nosys");
    let c = ChatTemplate::detect(Some(&t), |_| false);
    let mut msgs = vec![];
    if with_sys {
        msgs.push(Msg { role: Role::System, content: "Du bist hilfreich." });
    }
    msgs.extend([
        Msg { role: Role::User, content: "Hallo!" },
        Msg { role: Role::Assistant, content: "Hi, wie kann ich helfen?" },
        Msg { role: Role::User, content: "Was ist 2+2?" },
    ]);
    let p = c.render(&msgs, think);
    print!("{}", p.parts.iter().map(|(t, _)| t.as_str()).collect::<String>());
}
