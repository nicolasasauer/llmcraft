//! Kleine Helfer für die Terminalausgabe: Farben (nur im Terminal und ohne
//! `NO_COLOR`), Statuszeilen und einfache Tabellen.

use std::io::IsTerminal;
use std::sync::OnceLock;

fn color_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NO_COLOR").is_none() && std::io::stderr().is_terminal())
}

fn paint(code: &str, s: &str) -> String {
    if color_enabled() {
        format!("\x1b[{code}m{s}\x1b[0m")
    } else {
        s.to_string()
    }
}

pub fn dim(s: &str) -> String {
    paint("2", s)
}
pub fn bold(s: &str) -> String {
    paint("1", s)
}
pub fn green(s: &str) -> String {
    paint("32", s)
}
pub fn yellow(s: &str) -> String {
    paint("33", s)
}
pub fn red(s: &str) -> String {
    paint("31", s)
}

pub fn ok(msg: &str) {
    println!("  {}   {msg}", green("[ok]"));
}
pub fn warn(msg: &str) {
    println!("  {}    {msg}", yellow("[!]"));
}
pub fn fail(msg: &str) {
    println!("  {}  {msg}", red("[--]"));
}
pub fn hint(msg: &str) {
    println!("         {}", dim(&format!("→ {msg}")));
}
pub fn section(title: &str) {
    println!("{}", bold(title));
}

/// Sichtbare Breite ohne ANSI-Farbcodes.
fn visible_len(s: &str) -> usize {
    let mut n = 0;
    let mut in_esc = false;
    for c in s.chars() {
        match (in_esc, c) {
            (false, '\x1b') => in_esc = true,
            (true, 'm') => in_esc = false,
            (true, _) => {}
            (false, _) => n += 1,
        }
    }
    n
}

/// Gibt eine Tabelle mit ausgerichteten Spalten aus.
pub fn table(header: &[&str], rows: &[Vec<String>]) {
    let cols = header.len();
    let mut width: Vec<usize> = header.iter().map(|h| visible_len(h)).collect();
    for r in rows {
        for (i, c) in r.iter().enumerate().take(cols) {
            width[i] = width[i].max(visible_len(c));
        }
    }
    let line = |cells: Vec<String>| {
        let mut s = String::new();
        for (i, c) in cells.iter().enumerate() {
            s.push_str(c);
            if i + 1 < cells.len() {
                s.push_str(&" ".repeat(width[i] - visible_len(c) + 2));
            }
        }
        s
    };
    println!("{}", bold(&line(header.iter().map(|s| s.to_string()).collect())));
    for r in rows {
        println!("{}", line(r.clone()));
    }
}

pub fn print_json<T: serde::Serialize>(v: &T) -> anyhow::Result<()> {
    println!("{}", serde_json::to_string_pretty(v)?);
    Ok(())
}
