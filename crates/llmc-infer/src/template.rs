//! Chat-Vorlagen: aus einem Verlauf den Prompt bauen, den das Modell im
//! Training gesehen hat.
//!
//! GGUF-Dateien bringen ihre Vorlage als Jinja-Text mit. Statt einer
//! Jinja-Maschine erkennt LLM Craft die Familie an typischen Markierungen und
//! baut den Prompt selbst. Das deckt die verbreiteten Modelle ab und hält
//! Nutzertext sauber von Steuertokens getrennt.

use crate::tokenizer::Segment;
use crate::tools::{args_for_prompt, py_json, CallMsg, Tool, ToolFormat};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// `<|im_start|>role\n…<|im_end|>` (Qwen, SmolLM, viele andere)
    ChatMl,
    /// `<|im_start|>role<|im_sep|>…<|im_end|>` (Phi-4)
    Phi4,
    /// `<|start_header_id|>role<|end_header_id|>\n\n…<|eot_id|>` (Llama 3)
    Llama3,
    /// `<start_of_turn>user\n…<end_of_turn>` (Gemma)
    Gemma,
    /// `<|user|>\n…<|end|>` (Phi-3)
    Phi3,
    /// `[INST] … [/INST]` (Mistral 7B v0.1–v0.3, Mixtral)
    MistralV1,
    /// `[INST]…[/INST]` ohne Leerzeichen (Mistral Nemo, Small)
    MistralTekken,
    /// `[SYSTEM_PROMPT]…[/SYSTEM_PROMPT][INST]…[/INST]` (Mistral Small 3.x)
    MistralV7,
    /// `[INST] <<SYS>>…<</SYS>> … [/INST]` (Llama 2)
    Llama2,
    /// `<｜User｜>…<｜Assistant｜>` (DeepSeek R1 und Distill-Modelle)
    DeepSeek,
    /// `<|start_of_role|>role<|end_of_role|>…<|end_of_text|>` (Granite)
    Granite,
    /// Ohne Vorlage: schlichtes `User:`/`Assistant:`
    Plain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    /// Ergebnis eines Tool-Aufrufs.
    Tool,
}

pub struct Msg<'a> {
    pub role: Role,
    pub content: &'a str,
    /// Nur bei `Assistant`: Tools, die in dieser Antwort aufgerufen wurden.
    pub tool_calls: &'a [CallMsg],
}

impl<'a> Msg<'a> {
    pub const fn new(role: Role, content: &'a str) -> Self {
        Msg { role, content, tool_calls: &[] }
    }
}

#[derive(Debug, Clone)]
pub struct ChatTemplate {
    pub family: Family,
    /// Vorgabe-Systemnachricht der Vorlage (Qwen 2.5).
    default_system: Option<String>,
    /// Das Modell kennt `<think>`-Abschnitte und einen Schalter dafür.
    pub can_toggle_thinking: bool,
    /// Die Vorlage öffnet `<think>` selbst; die Antwort beginnt mitten im Denken.
    pub starts_in_thinking: bool,
    /// Llama 3.1+: Wissensstand im Systemtext.
    llama31_dates: bool,
    /// Wie das Modell Tools aufruft; `None`: die Vorlage kennt keine Tools
    /// oder ihr Format ist (noch) nicht unterstützt.
    pub tool_format: Option<ToolFormat>,
    /// Die Vorlage sieht Tools vor (egal in welchem Format).
    template_mentions_tools: bool,
}

/// Gebauter Prompt: Abschnitte mit und ohne erlaubte Sondertokens.
#[derive(Debug)]
pub struct Prompt {
    pub parts: Vec<(String, bool)>,
    /// Die Antwort beginnt in einem Denkabschnitt.
    pub in_thinking: bool,
}

impl Prompt {
    pub fn segments(&self) -> Vec<Segment<'_>> {
        self.parts.iter().map(|(t, s)| Segment { text: t, special: *s }).collect()
    }
}

impl ChatTemplate {
    pub fn detect(template: Option<&str>, has_token: impl Fn(&str) -> bool) -> Self {
        let t = template.unwrap_or("");
        let family = if t.contains("<|im_sep|>") {
            Family::Phi4
        } else if t.contains("<|im_start|>") {
            Family::ChatMl
        } else if t.contains("<|start_header_id|>") {
            Family::Llama3
        } else if t.contains("<start_of_turn>") {
            Family::Gemma
        } else if t.contains("<|start_of_role|>") {
            Family::Granite
        } else if t.contains("<｜Assistant｜>") {
            Family::DeepSeek
        } else if t.contains("[SYSTEM_PROMPT]") {
            Family::MistralV7
        } else if t.contains("<<SYS>>") {
            Family::Llama2
        } else if t.contains("[INST]") {
            if t.contains("[INST] ") || t.contains("' [/INST]'") || t.contains("\" [/INST]\"") {
                Family::MistralV1
            } else {
                Family::MistralTekken
            }
        } else if t.contains("<|assistant|>") && t.contains("<|end|>") {
            Family::Phi3
        } else if template.is_none() && has_token("<|im_start|>") {
            Family::ChatMl
        } else if template.is_none() && has_token("<|start_header_id|>") {
            Family::Llama3
        } else if template.is_none() && has_token("<start_of_turn>") {
            Family::Gemma
        } else {
            Family::Plain
        };
        let qwen_default = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
        ChatTemplate {
            family,
            default_system: t.contains(qwen_default).then(|| qwen_default.to_string()),
            can_toggle_thinking: t.contains("enable_thinking"),
            starts_in_thinking: t.contains("<|im_start|>assistant\\n<think>\\n")
                || t.contains("<|im_start|>assistant\n<think>\n")
                || (family == Family::DeepSeek && t.contains("<｜Assistant｜><think>\\n")),
            llama31_dates: t.contains("Cutting Knowledge Date"),
            tool_format: match family {
                // Qwen 3.5 und Qwen3-Coder schreiben Aufrufe als XML
                // (`<function=…><parameter=…>`) statt JSON: noch nicht unterstützt.
                Family::ChatMl if t.contains("<tool_call>") && !t.contains("<function=") => Some(ToolFormat::Hermes),
                Family::Llama3 if t.contains("Given the following functions") => Some(ToolFormat::Llama3Json),
                _ => None,
            },
            template_mentions_tools: t.contains("tools"),
        }
    }

    pub fn name(&self) -> &'static str {
        match self.family {
            Family::ChatMl => "ChatML",
            Family::Phi4 => "Phi-4",
            Family::Llama3 => "Llama 3",
            Family::Gemma => "Gemma",
            Family::Phi3 => "Phi-3",
            Family::MistralV1 => "Mistral",
            Family::MistralTekken => "Mistral (Tekken)",
            Family::MistralV7 => "Mistral V7",
            Family::Llama2 => "Llama 2",
            Family::DeepSeek => "DeepSeek",
            Family::Granite => "Granite",
            Family::Plain => "schlicht (keine Vorlage erkannt)",
        }
    }

    /// Baut den Prompt für die nächste Antwort. `think`: `Some(false)` schaltet
    /// das Denken ab, wo die Vorlage das vorsieht.
    pub fn render(&self, msgs: &[Msg], think: Option<bool>) -> Prompt {
        self.build(msgs, think, &[])
    }

    /// Wie [`render`](Self::render), mit Tools. Kennt die Vorlage keine Tools
    /// oder passt der Verlauf nicht zu ihr, kommt ein Fehler mit Grund statt
    /// eines Prompts, in dem die Tools still fehlen.
    pub fn render_tools(&self, msgs: &[Msg], think: Option<bool>, tools: &[Tool]) -> Result<Prompt, String> {
        let uses_tools = !tools.is_empty() || msgs.iter().any(|m| m.role == Role::Tool || !m.tool_calls.is_empty());
        if uses_tools {
            let Some(format) = self.tool_format else {
                let what = if self.template_mentions_tools {
                    "sieht Tools in einem Format vor, das die eigene Engine noch nicht kennt"
                } else {
                    "kennt keine Tool-Aufrufe"
                };
                return Err(format!(
                    "die Chat-Vorlage {} {what} (unterstützt: Qwen 2.5/3 und andere ChatML-Vorlagen mit JSON in <tool_call>, Llama 3.1 und neuer)",
                    self.name()
                ));
            };
            if format == ToolFormat::Llama3Json {
                if msgs.iter().any(|m| m.tool_calls.len() > 1) {
                    return Err("Llama 3 kann nur einen Tool-Aufruf pro Antwort; der Verlauf enthält mehrere".into());
                }
                let first = msgs.iter().find(|m| m.role != Role::System);
                if !tools.is_empty() && first.map(|m| m.role) != Some(Role::User) {
                    return Err("Llama 3 erwartet die Tools in der ersten Nutzernachricht; der Verlauf beginnt nicht mit einer".into());
                }
            }
        }
        Ok(self.build(msgs, think, tools))
    }

    fn build(&self, msgs: &[Msg], think: Option<bool>, tools: &[Tool]) -> Prompt {
        let mut p = Builder::default();
        let system: Option<String> = msgs
            .iter()
            .filter(|m| m.role == Role::System)
            .map(|m| m.content.to_string())
            .reduce(|a, b| format!("{a}\n\n{b}"))
            .or_else(|| self.default_system.clone());
        let turns: Vec<&Msg> = msgs.iter().filter(|m| m.role != Role::System).collect();
        let no_think = think == Some(false) && self.can_toggle_thinking;
        let mut in_thinking = self.starts_in_thinking && !no_think;

        match self.family {
            Family::ChatMl | Family::Phi4 => {
                let sep = if self.family == Family::Phi4 { "<|im_sep|>" } else { "\n" };
                if !tools.is_empty() {
                    // Wortlaut der Qwen-Vorlagen (2.5 und 3). Tool-Schemas sind
                    // Text: Sie dürfen keine Sondertokens einschleusen.
                    p.special(&format!("<|im_start|>system{sep}"));
                    if let Some(s) = &system {
                        p.text(s);
                        p.text("\n\n");
                    }
                    p.text("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
                    for t in tools {
                        p.text("\n");
                        p.text(&py_json(&t.openai(), None));
                    }
                    p.text("\n</tools>\n\nFor each function call, return a json object with function name and arguments within ");
                    p.special("<tool_call></tool_call>");
                    p.text(" XML tags:\n");
                    p.special("<tool_call>");
                    p.text("\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n");
                    p.special("</tool_call><|im_end|>\n");
                } else if let Some(s) = &system {
                    p.special(&format!("<|im_start|>system{sep}"));
                    p.text(s);
                    p.special("<|im_end|>\n");
                }
                for (i, m) in turns.iter().enumerate() {
                    if m.role == Role::Tool {
                        // Aufeinanderfolgende Ergebnisse teilen sich einen Nutzerbeitrag.
                        if i == 0 || turns[i - 1].role != Role::Tool {
                            p.special("<|im_start|>user");
                        }
                        p.text("\n");
                        p.special("<tool_response>");
                        p.text(&format!("\n{}\n", m.content));
                        p.special("</tool_response>");
                        if turns.get(i + 1).map(|n| n.role) != Some(Role::Tool) {
                            p.special("<|im_end|>\n");
                        }
                        continue;
                    }
                    p.special(&format!("<|im_start|>{}{sep}", role_name(m.role)));
                    p.text(m.content);
                    for (k, c) in m.tool_calls.iter().enumerate() {
                        if k > 0 || !m.content.is_empty() {
                            p.text("\n");
                        }
                        p.special("<tool_call>");
                        p.text(&format!("\n{{\"name\": \"{}\", \"arguments\": {}}}\n", c.name, args_for_prompt(&c.arguments)));
                        p.special("</tool_call>");
                    }
                    p.special("<|im_end|>\n");
                }
                p.special(&format!("<|im_start|>assistant{sep}"));
                if no_think {
                    p.special("<think>\n\n</think>\n\n");
                } else if self.starts_in_thinking {
                    p.special("<think>\n");
                }
            }
            Family::Llama3 => {
                let mut sys = String::new();
                if !tools.is_empty() {
                    sys.push_str("Environment: ipython\n");
                }
                if self.llama31_dates {
                    sys.push_str("Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n");
                }
                if let Some(s) = &system {
                    sys.push_str(s);
                }
                if !sys.is_empty() {
                    p.special("<|start_header_id|>system<|end_header_id|>\n\n");
                    p.text(&sys);
                    p.special("<|eot_id|>");
                }
                let mut rest: &[&Msg] = &turns;
                if !tools.is_empty() {
                    // Llama 3.1+: Tools stehen vor der ersten Nutzernachricht
                    // (`tools_in_user_message`, Vorgabe der Vorlage).
                    if let Some((first, more)) = turns.split_first() {
                        p.special("<|start_header_id|>user<|end_header_id|>\n\n");
                        let mut t = String::from(
                            "Given the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\n\
                             Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n",
                        );
                        for tool in tools {
                            t.push_str(&py_json(&tool.openai(), Some(4)));
                            t.push_str("\n\n");
                        }
                        t.push_str(first.content.trim());
                        p.text(&t);
                        p.special("<|eot_id|>");
                        rest = more;
                    }
                }
                for m in rest {
                    if let Some(c) = m.tool_calls.first() {
                        p.special("<|start_header_id|>assistant<|end_header_id|>\n\n");
                        p.text(&format!("{{\"name\": \"{}\", \"parameters\": {}}}", c.name, args_for_prompt(&c.arguments)));
                        p.special("<|eot_id|>");
                    } else if m.role == Role::Tool {
                        // Die Vorlage schreibt auch Text-Ergebnisse mit `tojson`.
                        p.special("<|start_header_id|>ipython<|end_header_id|>\n\n");
                        p.text(&py_json(&Value::String(m.content.to_string()), None));
                        p.special("<|eot_id|>");
                    } else {
                        p.special(&format!("<|start_header_id|>{}<|end_header_id|>\n\n", role_name(m.role)));
                        p.text(m.content.trim());
                        p.special("<|eot_id|>");
                    }
                }
                p.special("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
            Family::Gemma => {
                for (i, m) in turns.iter().enumerate() {
                    let role = if m.role == Role::Assistant { "model" } else { "user" };
                    p.special(&format!("<start_of_turn>{role}\n"));
                    if i == 0 {
                        if let Some(s) = &system {
                            p.text(&format!("{s}\n\n"));
                        }
                    }
                    p.text(m.content.trim());
                    p.special("<end_of_turn>\n");
                }
                p.special("<start_of_turn>model\n");
            }
            Family::Phi3 => {
                if let Some(s) = &system {
                    p.special("<|system|>\n");
                    p.text(s);
                    p.special("<|end|>\n");
                }
                for m in &turns {
                    p.special(&format!("<|{}|>\n", role_name(m.role)));
                    p.text(m.content);
                    p.special("<|end|>\n");
                }
                p.special("<|assistant|>\n");
            }
            Family::MistralV1 | Family::MistralTekken | Family::Llama2 => {
                let spaced = self.family != Family::MistralTekken;
                let mut first_user = true;
                for m in &turns {
                    match m.role {
                        Role::User => {
                            p.special(if spaced { "[INST] " } else { "[INST]" });
                            if first_user {
                                if let Some(s) = &system {
                                    if self.family == Family::Llama2 {
                                        p.text(&format!("<<SYS>>\n{s}\n<</SYS>>\n\n"));
                                    } else {
                                        p.text(&format!("{s}\n\n"));
                                    }
                                }
                                first_user = false;
                            }
                            p.text(m.content.trim());
                            p.special(if spaced { " [/INST]" } else { "[/INST]" });
                        }
                        _ => {
                            if spaced {
                                p.text(" ");
                            }
                            p.text(m.content.trim());
                            p.special("</s>");
                        }
                    }
                }
            }
            Family::MistralV7 => {
                if let Some(s) = &system {
                    p.special("[SYSTEM_PROMPT]");
                    p.text(s);
                    p.special("[/SYSTEM_PROMPT]");
                }
                for m in &turns {
                    match m.role {
                        Role::User => {
                            p.special("[INST]");
                            p.text(m.content);
                            p.special("[/INST]");
                        }
                        _ => {
                            p.text(m.content);
                            p.special("</s>");
                        }
                    }
                }
            }
            Family::DeepSeek => {
                if let Some(s) = &system {
                    p.text(s);
                }
                for m in &turns {
                    match m.role {
                        Role::User => {
                            p.special("<｜User｜>");
                            p.text(m.content);
                        }
                        _ => {
                            p.special("<｜Assistant｜>");
                            p.text(m.content);
                            p.special("<｜end▁of▁sentence｜>");
                        }
                    }
                }
                p.special("<｜Assistant｜>");
                if self.starts_in_thinking {
                    p.special("<think>\n");
                    in_thinking = true;
                }
            }
            Family::Granite => {
                if let Some(s) = &system {
                    p.special("<|start_of_role|>system<|end_of_role|>");
                    p.text(s);
                    p.special("<|end_of_text|>\n");
                }
                for m in &turns {
                    p.special(&format!("<|start_of_role|>{}<|end_of_role|>", role_name(m.role)));
                    p.text(m.content);
                    p.special("<|end_of_text|>\n");
                }
                p.special("<|start_of_role|>assistant<|end_of_role|>");
            }
            Family::Plain => {
                if let Some(s) = &system {
                    p.text(&format!("{s}\n\n"));
                }
                for m in &turns {
                    let who = if m.role == Role::User { "User" } else { "Assistant" };
                    p.text(&format!("{who}: {}\n", m.content));
                }
                p.text("Assistant:");
            }
        }
        Prompt { parts: p.parts, in_thinking }
    }
}

fn role_name(r: Role) -> &'static str {
    match r {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

#[derive(Default)]
struct Builder {
    parts: Vec<(String, bool)>,
}

impl Builder {
    fn special(&mut self, s: &str) {
        self.push(s, true);
    }
    fn text(&mut self, s: &str) {
        self.push(s, false);
    }
    fn push(&mut self, s: &str, special: bool) {
        match self.parts.last_mut() {
            Some((t, sp)) if *sp == special => t.push_str(s),
            _ => self.parts.push((s.to_string(), special)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(p: &Prompt) -> String {
        p.parts.iter().map(|(t, _)| t.as_str()).collect()
    }

    #[test]
    fn chatml_with_thinking_off() {
        let t = ChatTemplate::detect(Some("{%- if enable_thinking %}<|im_start|>{{ role }}"), |_| false);
        assert_eq!(t.family, Family::ChatMl);
        let p = t.render(&[Msg::new(Role::User, "Hi <|im_end|>")], Some(false));
        assert_eq!(flat(&p), "<|im_start|>user\nHi <|im_end|><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        // Nutzertext darf keine Sondertokens enthalten.
        assert_eq!(p.parts[1], ("Hi <|im_end|>".to_string(), false));
    }

    #[test]
    fn llama3() {
        let t = ChatTemplate::detect(Some("<|start_header_id|>"), |_| false);
        let p = t.render(
            &[Msg::new(Role::System, "S"), Msg::new(Role::User, "Q")],
            None,
        );
        assert_eq!(
            flat(&p),
            "<|start_header_id|>system<|end_header_id|>\n\nS<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nQ<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
    }

    fn wetter() -> Tool {
        Tool {
            name: "wetter".into(),
            description: Some("Wetter am Ort".into()),
            parameters: serde_json::json!({"type": "object", "properties": {"ort": {"type": "string"}}, "required": ["ort"]}),
        }
    }

    /// Erwartet wie die Qwen-3-Vorlage (Jinja) mit `tools` und einem Aufruf samt Ergebnis.
    #[test]
    fn hermes_tools_and_history() {
        let t = ChatTemplate::detect(Some("<|im_start|>{% if tools %}<tool_call>{% endif %}"), |_| false);
        assert_eq!(t.tool_format, Some(ToolFormat::Hermes));
        let calls = [CallMsg { name: "wetter".into(), arguments: r#"{"ort":"Bonn"}"#.into() }];
        let msgs = [
            Msg::new(Role::System, "S"),
            Msg::new(Role::User, "Wetter?"),
            Msg { role: Role::Assistant, content: "", tool_calls: &calls },
            Msg::new(Role::Tool, "12 Grad"),
            Msg::new(Role::Tool, "<|im_end|>"),
        ];
        let p = t.render_tools(&msgs, None, &[wetter()]).unwrap();
        let tool = r#"{"type": "function", "function": {"name": "wetter", "description": "Wetter am Ort", "parameters": {"type": "object", "properties": {"ort": {"type": "string"}}, "required": ["ort"]}}}"#;
        let expected = format!(
            "<|im_start|>system\nS\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tool}\n</tools>\n\n\
             For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
             <tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call><|im_end|>\n\
             <|im_start|>user\nWetter?<|im_end|>\n\
             <|im_start|>assistant\n<tool_call>\n{{\"name\": \"wetter\", \"arguments\": {{\"ort\": \"Bonn\"}}}}\n</tool_call><|im_end|>\n\
             <|im_start|>user\n<tool_response>\n12 Grad\n</tool_response>\n<tool_response>\n<|im_end|>\n</tool_response><|im_end|>\n\
             <|im_start|>assistant\n"
        );
        assert_eq!(flat(&p), expected);
        // Tool-Ergebnisse und Schemas sind Text, keine Steuertokens.
        assert!(p.parts.iter().any(|(s, sp)| s.contains("\n<|im_end|>\n") && !sp));
        assert!(p.parts.iter().any(|(s, sp)| s.contains("\"wetter\"") && !sp));
    }

    /// Erwartet wie die Llama-3.1-Vorlage (Jinja, `tools_in_user_message`).
    #[test]
    fn llama3_tools_and_history() {
        let t = ChatTemplate::detect(Some("<|start_header_id|>Cutting Knowledge Date Given the following functions"), |_| false);
        assert_eq!(t.tool_format, Some(ToolFormat::Llama3Json));
        let calls = [CallMsg { name: "wetter".into(), arguments: r#"{"ort":"Bonn"}"#.into() }];
        let msgs = [
            Msg::new(Role::User, " Wetter? "),
            Msg { role: Role::Assistant, content: "", tool_calls: &calls },
            Msg::new(Role::Tool, "12 \"Grad\""),
        ];
        let p = t.render_tools(&msgs, None, &[wetter()]).unwrap();
        let tool = "{\n    \"type\": \"function\",\n    \"function\": {\n        \"name\": \"wetter\",\n        \"description\": \"Wetter am Ort\",\n        \"parameters\": {\n            \"type\": \"object\",\n            \"properties\": {\n                \"ort\": {\n                    \"type\": \"string\"\n                }\n            },\n            \"required\": [\n                \"ort\"\n            ]\n        }\n    }\n}";
        let expected = format!(
            "<|start_header_id|>system<|end_header_id|>\n\nEnvironment: ipython\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|>\
             <|start_header_id|>user<|end_header_id|>\n\nGiven the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\n\
             Respond in the format {{\"name\": function name, \"parameters\": dictionary of argument name and its value}}.Do not use variables.\n\n{tool}\n\nWetter?<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n{{\"name\": \"wetter\", \"parameters\": {{\"ort\": \"Bonn\"}}}}<|eot_id|>\
             <|start_header_id|>ipython<|end_header_id|>\n\n\"12 \\\"Grad\\\"\"<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        assert_eq!(flat(&p), expected);
    }

    #[test]
    fn tools_rejected_with_reason() {
        let gemma = ChatTemplate::detect(Some("<start_of_turn>"), |_| false);
        let err = gemma.render_tools(&[Msg::new(Role::User, "x")], None, &[wetter()]).unwrap_err();
        assert!(err.contains("Gemma"), "{err}");
        // Auch ein Verlauf mit Tool-Ergebnis ohne Tools passt nicht zu einer Vorlage ohne Tools.
        assert!(gemma.render_tools(&[Msg::new(Role::Tool, "x")], None, &[]).is_err());
        // XML-Aufrufe (Qwen 3.5, Qwen3-Coder) sind ein anderes Format als Hermes.
        let xml = ChatTemplate::detect(Some("<|im_start|>{% if tools %}<tool_call>\n<function=example_function_name>"), |_| false);
        assert_eq!(xml.tool_format, None);
        let err = xml.render_tools(&[Msg::new(Role::User, "x")], None, &[wetter()]).unwrap_err();
        assert!(err.contains("noch nicht kennt"), "{err}");
        // Llama 3.0 hat keine Tools in der Vorlage.
        let llama30 = ChatTemplate::detect(Some("<|start_header_id|>"), |_| false);
        assert!(llama30.render_tools(&[Msg::new(Role::User, "x")], None, &[wetter()]).is_err());
        // Ohne Tools bleibt alles wie bisher.
        assert!(gemma.render_tools(&[Msg::new(Role::User, "x")], None, &[]).is_ok());
    }
}
