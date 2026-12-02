//! Tool-Aufrufe: Tool-Definitionen so ins Prompt bringen, wie das Modell sie
//! im Training gesehen hat, und Aufrufe aus der Ausgabe lesen.
//!
//! Unterstützt werden die zwei verbreiteten Formate:
//!
//! * [`ToolFormat::Hermes`]: `<tool_call>{"name": …, "arguments": …}</tool_call>`
//!   (Qwen 2.5/3 und andere ChatML-Modelle, deren Vorlage `<tool_call>` kennt)
//! * [`ToolFormat::Llama3Json`]: die ganze Antwort ist `{"name": …, "parameters": …}`
//!   (Llama 3.1, 3.2, 3.3)
//!
//! Andere Vorlagen lehnen Tools mit Grund ab, statt sie still wegzulassen.

use crate::session::GenEvent;
use serde_json::Value;

/// Ein Tool, das das Modell aufrufen darf.
#[derive(Debug, Clone, PartialEq)]
pub struct Tool {
    pub name: String,
    pub description: Option<String>,
    /// JSON-Schema der Argumente.
    pub parameters: Value,
}

impl Tool {
    /// `{"type": "function", "function": {"name", "description", "parameters"}}`
    /// in der Reihenfolge der Hugging-Face-Vorlagen.
    pub fn openai(&self) -> Value {
        let mut f = serde_json::Map::new();
        f.insert("name".into(), self.name.clone().into());
        if let Some(d) = &self.description {
            f.insert("description".into(), d.clone().into());
        }
        f.insert("parameters".into(), self.parameters.clone());
        let mut o = serde_json::Map::new();
        o.insert("type".into(), "function".into());
        o.insert("function".into(), Value::Object(f));
        Value::Object(o)
    }
}

/// Ein früherer Tool-Aufruf im Verlauf.
#[derive(Debug, Clone, PartialEq)]
pub struct CallMsg {
    pub name: String,
    /// Argumente als JSON-Text.
    pub arguments: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolFormat {
    /// `<tool_call>…</tool_call>` (Qwen, Hermes)
    Hermes,
    /// Die ganze Antwort ist ein JSON-Objekt (Llama 3.1+)
    Llama3Json,
}

/// JSON wie Pythons `json.dumps(…, ensure_ascii=False)`, also wie `tojson` in
/// den Jinja-Vorlagen: `", "` und `": "` als Trenner, mit `indent` mehrzeilig.
pub fn py_json(v: &Value, indent: Option<usize>) -> String {
    let mut out = String::new();
    write_py(v, indent, 0, &mut out);
    out
}

fn write_py(v: &Value, indent: Option<usize>, level: usize, out: &mut String) {
    let newline = |out: &mut String, level: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.extend(std::iter::repeat(' ').take(n * level));
        }
    };
    let item_sep = if indent.is_some() { "," } else { ", " };
    match v {
        Value::Array(a) if !a.is_empty() => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                newline(out, level + 1);
                write_py(x, indent, level + 1, out);
            }
            newline(out, level);
            out.push(']');
        }
        Value::Object(o) if !o.is_empty() => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                newline(out, level + 1);
                out.push_str(&Value::String(k.clone()).to_string());
                out.push_str(": ");
                write_py(x, indent, level + 1, out);
            }
            newline(out, level);
            out.push('}');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// Argumente fürs Prompt: gültiges JSON neu geschrieben wie `tojson`, sonst
/// der Text unverändert (nichts wird erfunden).
pub(crate) fn args_for_prompt(arguments: &str) -> String {
    match serde_json::from_str::<Value>(arguments) {
        Ok(v) => py_json(&v, None),
        Err(_) => arguments.to_string(),
    }
}

/// Liest ein Aufruf-Objekt `{"name": …, "arguments"|"parameters": …}`.
/// Argumente als Text kommen so zurück, wie sie sind; ein Objekt wird kompakt
/// geschrieben.
fn parse_call(text: &str) -> Option<(String, String)> {
    let v: Value = serde_json::from_str(text.trim()).ok()?;
    let o = v.as_object()?;
    let name = o.get("name")?.as_str()?.to_string();
    if name.is_empty() {
        return None;
    }
    let args = match o.get("arguments").or_else(|| o.get("parameters")) {
        None => "{}".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(a @ Value::Object(_)) => a.to_string(),
        Some(_) => return None,
    };
    Some((name, args))
}

/// Hüllen um einen Aufruf. `<tool_call>` ist das Format der Vorlagen; die
/// anderen schreiben manche Modelle trotzdem (Qwen2.5-Coder z. B. `<tools>`),
/// llama.cpp liest sie ebenso. Gilt nur, wenn der Inhalt ein Aufruf ist.
const WRAPPERS: [(&str, &str); 3] =
    [("<tool_call>", "</tool_call>"), ("<tools>", "</tools>"), ("<function_call>", "</function_call>")];

/// Trennt Tool-Aufrufe aus dem Antwortstrom heraus. Was sich nicht als Aufruf
/// lesen lässt, bleibt unverändert Antworttext.
pub(crate) struct ToolParser {
    format: Option<ToolFormat>,
    held: String,
    /// Index in [`WRAPPERS`], solange ein Aufruf offen ist.
    in_call: Option<usize>,
    /// Leerraum vor der offenen Hülle: fällt weg, wenn ein Aufruf folgt,
    /// sonst gehört er zum Text.
    space_before: String,
    /// Nach einem Aufruf: Leerraum davor nicht als Antwort ausgeben.
    after_call: bool,
    /// Llama 3: Antwort beginnt mit `{` und wird bis zum Ende gesammelt.
    /// `None`: noch nicht entschieden.
    llama_json: Option<bool>,
}

impl ToolParser {
    pub fn new(format: Option<ToolFormat>) -> Self {
        Self { format, held: String::new(), in_call: None, space_before: String::new(), after_call: false, llama_json: None }
    }

    pub fn push(&mut self, ev: GenEvent) -> Vec<GenEvent> {
        let text = match (self.format, ev) {
            (Some(_), GenEvent::Content(t)) => t,
            (_, other) => return vec![other],
        };
        match self.format {
            Some(ToolFormat::Hermes) => self.hermes(text, false),
            Some(ToolFormat::Llama3Json) => self.llama(text),
            None => unreachable!(),
        }
    }

    pub fn finish(&mut self) -> Vec<GenEvent> {
        match self.format {
            Some(ToolFormat::Hermes) => self.hermes(String::new(), true),
            Some(ToolFormat::Llama3Json) => {
                let held = std::mem::take(&mut self.held);
                if held.is_empty() {
                    return Vec::new();
                }
                match parse_call(&held) {
                    Some((name, arguments)) => vec![GenEvent::ToolCall { name, arguments }],
                    None => vec![GenEvent::Content(held)],
                }
            }
            None => Vec::new(),
        }
    }

    fn llama(&mut self, text: String) -> Vec<GenEvent> {
        if self.llama_json.is_none() {
            let t = text.trim_start();
            if t.is_empty() {
                self.held.push_str(&text);
                return Vec::new();
            }
            self.llama_json = Some(t.starts_with('{'));
        }
        if self.llama_json == Some(true) {
            self.held.push_str(&text);
            Vec::new()
        } else {
            let mut t = std::mem::take(&mut self.held);
            t.push_str(&text);
            vec![GenEvent::Content(t)]
        }
    }

    fn hermes(&mut self, text: String, last: bool) -> Vec<GenEvent> {
        self.held.push_str(&text);
        let mut out = Vec::new();
        loop {
            if let Some(w) = self.in_call {
                let close = WRAPPERS[w].1;
                if let Some(i) = self.held.find(close) {
                    let body: String = self.held.drain(..i).collect();
                    self.held.drain(..close.len());
                    self.in_call = None;
                    out.push(self.call_or_text(w, body, true));
                    continue;
                }
                if last {
                    // Ohne Abschluss beendet: trotzdem lesbar? Sonst als Text.
                    let body = std::mem::take(&mut self.held);
                    self.in_call = None;
                    out.push(self.call_or_text(w, body, false));
                }
                break;
            }
            if self.after_call {
                let trimmed = self.held.trim_start().len();
                self.held.drain(..self.held.len() - trimmed);
                if self.held.is_empty() {
                    break;
                }
            }
            let open = WRAPPERS.iter().enumerate().filter_map(|(w, (o, _))| self.held.find(o).map(|i| (i, w))).min();
            if let Some((i, w)) = open {
                let before: String = self.held.drain(..i).collect();
                self.held.drain(..WRAPPERS[w].0.len());
                let text = before.trim_end();
                if !text.is_empty() {
                    out.push(GenEvent::Content(text.to_string()));
                }
                self.space_before = before[text.len()..].to_string();
                self.in_call = Some(w);
                continue;
            }
            // Zurückhalten: eine angefangene Hülle und Leerraum davor
            // (der vor einem Aufruf wegfällt).
            let cut = if last {
                self.held.len()
            } else {
                let partial = WRAPPERS.iter().map(|(o, _)| crate::session::partial_suffix(&self.held, o)).max().unwrap_or(0);
                self.held[..self.held.len() - partial].trim_end().len()
            };
            if cut > 0 {
                out.push(GenEvent::Content(self.held.drain(..cut).collect()));
                self.after_call = false;
            }
            break;
        }
        out
    }

    fn call_or_text(&mut self, w: usize, body: String, closed: bool) -> GenEvent {
        match parse_call(&body) {
            Some((name, arguments)) => {
                self.space_before.clear();
                self.after_call = true;
                GenEvent::ToolCall { name, arguments }
            }
            None => {
                let (open, close) = WRAPPERS[w];
                let mut t = format!("{}{open}{body}", std::mem::take(&mut self.space_before));
                if closed {
                    t.push_str(close);
                }
                GenEvent::Content(t)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(format: ToolFormat, chunks: &[&str]) -> Vec<GenEvent> {
        let mut p = ToolParser::new(Some(format));
        let mut out = Vec::new();
        for c in chunks {
            out.extend(p.push(GenEvent::Content(c.to_string())));
        }
        out.extend(p.finish());
        // Benachbarte Textstücke zusammenfassen, damit die Tests nicht an der Stückelung hängen.
        let mut merged: Vec<GenEvent> = Vec::new();
        for e in out {
            match (merged.last_mut(), e) {
                (Some(GenEvent::Content(a)), GenEvent::Content(b)) => a.push_str(&b),
                (_, e) => merged.push(e),
            }
        }
        merged
    }

    fn call(name: &str, args: &str) -> GenEvent {
        GenEvent::ToolCall { name: name.into(), arguments: args.into() }
    }

    #[test]
    fn py_json_matches_python() {
        let v = json!({"type": "function", "function": {"name": "f", "parameters": {"a": [1, "ü"], "e": {}}}});
        assert_eq!(py_json(&v, None), r#"{"type": "function", "function": {"name": "f", "parameters": {"a": [1, "ü"], "e": {}}}}"#);
        assert_eq!(py_json(&json!({"a": [1, 2]}), Some(4)), "{\n    \"a\": [\n        1,\n        2\n    ]\n}");
    }

    #[test]
    fn hermes_calls_split_across_chunks() {
        let evs = run(
            ToolFormat::Hermes,
            &["Ich schaue nach.\n<tool", "_call>\n{\"name\": \"wetter\", \"argu", "ments\": {\"ort\": \"Bonn\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"zeit\", \"arguments\": {}}\n</tool_call>"],
        );
        assert_eq!(
            evs,
            vec![GenEvent::Content("Ich schaue nach.".into()), call("wetter", r#"{"ort":"Bonn"}"#), call("zeit", "{}")]
        );
    }

    #[test]
    fn hermes_other_wrappers() {
        // So antwortet Qwen2.5-Coder-14B tatsächlich (gemessen mit der eigenen Engine).
        let evs = run(ToolFormat::Hermes, &["<tools", ">", "
{\"name\": \"wetter\", \"arguments\": {\"ort\": \"Bonn\"}}", "
</", "tools", ">"]);
        assert_eq!(evs, vec![call("wetter", r#"{"ort":"Bonn"}"#)]);
        // `<tools>` mit anderem Inhalt bleibt Text.
        assert_eq!(run(ToolFormat::Hermes, &["Liste: <tools>Hammer</tools>"]), vec![GenEvent::Content("Liste: <tools>Hammer</tools>".into())]);
    }

    #[test]
    fn hermes_keeps_unreadable_calls_as_text() {
        let evs = run(ToolFormat::Hermes, &["<tool_call>kein json</tool_call> Rest"]);
        assert_eq!(evs, vec![GenEvent::Content("<tool_call>kein json</tool_call> Rest".into())]);
        // Ohne Abschluss, aber lesbar: zählt als Aufruf.
        assert_eq!(run(ToolFormat::Hermes, &["<tool_call>\n{\"name\": \"f\"}"]), vec![call("f", "{}")]);
        // Ein angefangenes `<tool` am Ende geht nicht verloren.
        assert_eq!(run(ToolFormat::Hermes, &["a <tool"]), vec![GenEvent::Content("a <tool".into())]);
    }

    #[test]
    fn llama_json_answer() {
        assert_eq!(
            run(ToolFormat::Llama3Json, &["{\"name\": \"wetter\", ", "\"parameters\": {\"ort\": \"Bonn\"}}"]),
            vec![call("wetter", r#"{"ort":"Bonn"}"#)]
        );
        assert_eq!(run(ToolFormat::Llama3Json, &["Hallo", " Welt"]), vec![GenEvent::Content("Hallo Welt".into())]);
        assert_eq!(run(ToolFormat::Llama3Json, &["{kein json"]), vec![GenEvent::Content("{kein json".into())]);
    }

    #[test]
    fn reasoning_passes_through() {
        let mut p = ToolParser::new(Some(ToolFormat::Hermes));
        assert_eq!(p.push(GenEvent::Reasoning("<tool_call>".into())), vec![GenEvent::Reasoning("<tool_call>".into())]);
    }
}
