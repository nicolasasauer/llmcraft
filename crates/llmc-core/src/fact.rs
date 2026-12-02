//! `Fact`: ein Wert, der fehlen kann, samt Begründung.
//!
//! LLM Craft erfindet keine Zahlen. Jede Angabe, die nicht sicher vorliegt,
//! reist mit ihrem Sicherheitsgrad und einem Grund. Die Oberfläche zeigt dann
//! `—` mit Begründung statt einer `0`, die wie ein Messwert aussieht.

use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Certainty {
    /// Der Wert liegt vor.
    Known,
    /// Den Wert gibt es grundsätzlich, er war aber nicht zu ermitteln.
    Unknown,
    /// Diese Quelle kennt die Angabe nicht.
    Unsupported,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fact<T> {
    pub value: Option<T>,
    pub certainty: Certainty,
    pub note: Option<String>,
}

impl<T> Fact<T> {
    pub fn known(value: T) -> Self {
        Self { value: Some(value), certainty: Certainty::Known, note: None }
    }

    /// Bekannter Wert mit Zusatzhinweis (z. B. „Obergrenze“).
    pub fn known_with_note(value: T, note: impl Into<String>) -> Self {
        Self { value: Some(value), certainty: Certainty::Known, note: Some(note.into()) }
    }

    pub fn unknown(note: impl Into<String>) -> Self {
        Self { value: None, certainty: Certainty::Unknown, note: Some(note.into()) }
    }

    pub fn unsupported(note: impl Into<String>) -> Self {
        Self { value: None, certainty: Certainty::Unsupported, note: Some(note.into()) }
    }

    /// `Some(v)` wird bekannt, `None` unbekannt mit dem gegebenen Grund.
    pub fn from_option(value: Option<T>, note_if_missing: impl Into<String>) -> Self {
        match value {
            Some(v) => Self::known(v),
            None => Self::unknown(note_if_missing),
        }
    }

    pub fn get(&self) -> Option<&T> {
        self.value.as_ref()
    }

    pub fn is_known(&self) -> bool {
        self.value.is_some()
    }

    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> Fact<U> {
        Fact { value: self.value.map(f), certainty: self.certainty, note: self.note }
    }

    /// Text für die Anzeige: formatierter Wert oder `—`.
    pub fn show(&self, fmt: impl FnOnce(&T) -> String) -> String {
        match &self.value {
            Some(v) => fmt(v),
            None => "—".to_string(),
        }
    }

    /// Wie [`Fact::show`], hängt aber den Grund in Klammern an.
    pub fn explain(&self, fmt: impl FnOnce(&T) -> String) -> String {
        match (&self.value, &self.note) {
            (Some(v), Some(n)) => format!("{} ({n})", fmt(v)),
            (Some(v), None) => fmt(v),
            (None, Some(n)) => format!("— ({n})"),
            (None, None) => "—".to_string(),
        }
    }
}

impl<T: fmt::Display> fmt::Display for Fact<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.value {
            Some(v) => write!(f, "{v}"),
            None => write!(f, "—"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_shows_dash_with_reason() {
        let f: Fact<u64> = Fact::unknown("nicht auslesbar");
        assert_eq!(f.show(|v| v.to_string()), "—");
        assert_eq!(f.explain(|v| v.to_string()), "— (nicht auslesbar)");
    }

    #[test]
    fn serializes_like_the_gateway_contract() {
        let f = Fact::known(42u32);
        let json = serde_json::to_string(&f).unwrap();
        assert_eq!(json, r#"{"value":42,"certainty":"known","note":null}"#);
    }
}
