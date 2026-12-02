//! Gemeinsames Datenmodell von LLM Craft.

mod chat;
mod fact;
pub mod paths;

pub use chat::*;
pub use fact::{Certainty, Fact};

/// Prüft einen Modellnamen, bevor er an ein Backend oder eine CLI geht.
///
/// Erlaubt sind Buchstaben, Ziffern und `._:/@+-`, beginnend mit Buchstabe oder
/// Ziffer. Ein Name wie `--all` ginge sonst als Schalter an eine CLI.
pub fn validate_model_name(name: &str) -> Result<(), String> {
    let mut chars = name.chars();
    match chars.next() {
        None => return Err("Modellname ist leer".into()),
        Some(c) if !c.is_ascii_alphanumeric() => {
            return Err(format!("Modellname muss mit Buchstabe oder Ziffer beginnen: {name:?}"))
        }
        _ => {}
    }
    if let Some(bad) = chars.find(|c| !(c.is_ascii_alphanumeric() || "._:/@+-".contains(*c))) {
        return Err(format!("unerlaubtes Zeichen {bad:?} im Modellnamen {name:?}"));
    }
    if name.len() > 256 {
        return Err("Modellname ist länger als 256 Zeichen".into());
    }
    Ok(())
}

/// Bytes menschenlesbar (Basis 1024).
pub fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = bytes as f64;
    let mut i = 0;
    while v >= 1024.0 && i < UNITS.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{bytes} B")
    } else {
        format!("{v:.1} {}", UNITS[i])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_flag_like_names() {
        assert!(validate_model_name("--all").is_err());
        assert!(validate_model_name("qwen3:8b").is_ok());
        assert!(validate_model_name("bartowski/Qwen2.5-7B-Instruct-GGUF").is_ok());
        assert!(validate_model_name("a b").is_err());
    }

    #[test]
    fn formats_bytes() {
        assert_eq!(human_bytes(512), "512 B");
        assert_eq!(human_bytes(1536), "1.5 KiB");
        assert_eq!(human_bytes(1 << 30), "1.0 GiB");
    }
}
