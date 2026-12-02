//! Zeigt, welche Familie für Jinja-Vorlagen erkannt wird.

// Prüfwerkzeug, kein Produktcode: ein Abbruch mit Meldung ist hier das gewünschte Verhalten.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

fn main() {
    for p in std::env::args().skip(1) {
        let t = std::fs::read_to_string(&p).unwrap();
        let c = llmc_infer::ChatTemplate::detect(Some(&t), |_| false);
        println!(
            "{:<22} think={:<5} starts_in={:<5} {}",
            c.name(),
            c.can_toggle_thinking,
            c.starts_in_thinking,
            std::path::Path::new(&p).file_name().unwrap().to_string_lossy()
        );
    }
}
