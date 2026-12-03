//! Baut einen festen Beispielverlauf mit einer Vorlage (zum Vergleich mit Jinja).
use llmc_infer::{ChatTemplate, Msg, Role};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t = std::fs::read_to_string(&a[1]).unwrap();
    let think = match a.get(2).map(String::as_str) { Some("off") => Some(false), _ => None };
    let with_sys = a.get(3).map(String::as_str) != Some("nosys");
    let c = ChatTemplate::detect(Some(&t), |_| false);
    let mut msgs = vec![];
    if with_sys { msgs.push(Msg::new(Role::System, "Du bist hilfreich.")); }
    msgs.extend([
        Msg::new(Role::User, "Hallo!"),
        Msg::new(Role::Assistant, "Hi, wie kann ich helfen?"),
        Msg::new(Role::User, "Was ist 2+2?"),
    ]);
    let p = c.render(&msgs, think);
    print!("{}", p.parts.iter().map(|(t, _)| t.as_str()).collect::<String>());
}
