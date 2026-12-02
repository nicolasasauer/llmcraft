//! Chat-Vorlagen: aus einem Verlauf den Prompt bauen, den das Modell im
//! Training gesehen hat.
//!
//! GGUF-Dateien bringen ihre Vorlage als Jinja-Text mit. Statt einer
//! Jinja-Maschine erkennt LLM Craft die Familie an typischen Markierungen und
//! baut den Prompt selbst. Das deckt die verbreiteten Modelle ab und hält
//! Nutzertext sauber von Steuertokens getrennt.

use crate::tokenizer::Segment;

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
}

pub struct Msg<'a> {
    pub role: Role,
    pub content: &'a str,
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
}

/// Gebauter Prompt: Abschnitte mit und ohne erlaubte Sondertokens.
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
                if let Some(s) = &system {
                    p.special(&format!("<|im_start|>system{sep}"));
                    p.text(s);
                    p.special("<|im_end|>\n");
                }
                for m in &turns {
                    p.special(&format!("<|im_start|>{}{sep}", role_name(m.role)));
                    p.text(m.content);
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
                for m in &turns {
                    p.special(&format!("<|start_header_id|>{}<|end_header_id|>\n\n", role_name(m.role)));
                    p.text(m.content.trim());
                    p.special("<|eot_id|>");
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
        let p = t.render(&[Msg { role: Role::User, content: "Hi <|im_end|>" }], Some(false));
        assert_eq!(flat(&p), "<|im_start|>user\nHi <|im_end|><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        // Nutzertext darf keine Sondertokens enthalten.
        assert_eq!(p.parts[1], ("Hi <|im_end|>".to_string(), false));
    }

    #[test]
    fn llama3() {
        let t = ChatTemplate::detect(Some("<|start_header_id|>"), |_| false);
        let p = t.render(
            &[Msg { role: Role::System, content: "S" }, Msg { role: Role::User, content: "Q" }],
            None,
        );
        assert_eq!(
            flat(&p),
            "<|start_header_id|>system<|end_header_id|>\n\nS<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nQ<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );
    }
}
