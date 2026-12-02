//! Kleine Helfer für die JSON-Schemata der Befehlsparameter.

use serde_json::{Value, json};

/// Objekt mit diesen Eigenschaften, den Pflichtfeldern und keinen weiteren.
pub fn object(props: Value, required: &[&str]) -> Value {
    let mut o = json!({"type": "object", "properties": props, "additionalProperties": false});
    if !required.is_empty() {
        o["required"] = json!(required);
    }
    o
}

pub fn string(desc: &str) -> Value {
    json!({"type": "string", "description": desc})
}

pub fn integer(desc: &str, min: u64, max: u64) -> Value {
    json!({"type": "integer", "description": desc, "minimum": min, "maximum": max})
}

pub fn number(desc: &str, min: f64, max: f64) -> Value {
    json!({"type": "number", "description": desc, "minimum": min, "maximum": max})
}

pub fn boolean(desc: &str) -> Value {
    json!({"type": "boolean", "description": desc})
}

pub fn one_of(desc: &str, values: &[&str]) -> Value {
    json!({"type": "string", "description": desc, "enum": values})
}
