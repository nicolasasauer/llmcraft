//! Ein geladenes Modell mit Tokenizer, Chat-Vorlage und KV-Cache: nimmt einen
//! Verlauf entgegen und liefert die Antwort Stück für Stück.

use crate::model::{KvCache, Model};
use crate::sampler::{Sampler, SamplerConfig};
use crate::template::{ChatTemplate, Msg};
use crate::tokenizer::Tokenizer;
use std::path::Path;
use std::time::Instant;

pub struct Session {
    pub model: Model,
    pub tokenizer: Tokenizer,
    pub template: ChatTemplate,
    cache: KvCache,
    /// Tokens, deren Schlüssel und Werte im Cache liegen.
    cached: Vec<u32>,
}

#[derive(Debug, Clone, Default)]
pub struct GenerateParams {
    pub sampler: SamplerConfig,
    pub max_tokens: Option<usize>,
    /// `Some(false)` schaltet das Denken ab, wo die Vorlage es erlaubt.
    pub think: Option<bool>,
}

/// Was während der Antwort passiert.
#[derive(Debug, Clone, PartialEq)]
pub enum GenEvent {
    /// Prompt ist eingelesen, das erste Token folgt.
    PromptDone,
    Reasoning(String),
    Content(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// Das Modell hat sein Ende-Token geschrieben.
    Stop,
    /// `max_tokens` erreicht.
    Length,
    /// Der Kontext ist voll.
    ContextFull,
    /// Abgebrochen (der Empfänger wollte nicht mehr).
    Cancelled,
}

impl StopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            StopReason::Stop => "stop",
            StopReason::Length => "length",
            StopReason::ContextFull => "context_full",
            StopReason::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Stats {
    pub prompt_tokens: usize,
    /// Davon aus dem Cache wiederverwendet (nicht neu gerechnet).
    pub reused_tokens: usize,
    pub completion_tokens: usize,
    pub prompt_ms: f64,
    pub generate_ms: f64,
    pub stop: StopReason,
}

impl Session {
    pub fn load(path: &Path, context: usize) -> Result<Self, String> {
        let model = Model::load(path)?;
        let tokenizer = Tokenizer::from_gguf(&model.file)?;
        if tokenizer.vocab_size() > model.cfg.n_vocab {
            return Err(format!(
                "Vokabular ({}) ist größer als die Einbettungsmatrix ({})",
                tokenizer.vocab_size(),
                model.cfg.n_vocab
            ));
        }
        let template = ChatTemplate::detect(model.file.str("tokenizer.chat_template"), |t| tokenizer.token_id(t).is_some());
        let context = context.clamp(16, model.cfg.ctx_train.max(16));
        let cache = model.new_cache(context);
        Ok(Session { model, tokenizer, template, cache, cached: Vec::new() })
    }

    pub fn context(&self) -> usize {
        self.cache.capacity
    }

    /// Belegter Speicher des KV-Caches in Bytes.
    pub fn cache_bytes(&self) -> usize {
        self.cache.bytes()
    }

    /// Tokenisiert den Verlauf so, wie er ins Modell geht.
    pub fn prompt_tokens(&self, msgs: &[Msg], think: Option<bool>) -> (Vec<u32>, bool) {
        let prompt = self.template.render(msgs, think);
        (self.tokenizer.encode(&prompt.segments(), true), prompt.in_thinking)
    }

    /// Antwortet auf den Verlauf. `on` bekommt die Ereignisse; gibt es
    /// `false` zurück, endet die Antwort.
    pub fn chat(&mut self, msgs: &[Msg], params: &GenerateParams, mut on: impl FnMut(GenEvent) -> bool) -> Result<Stats, String> {
        let (tokens, in_thinking) = self.prompt_tokens(msgs, params.think);
        self.generate(&tokens, in_thinking, params, &mut on)
    }

    /// Erzeugt Text nach einer fertigen Tokenfolge.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        in_thinking: bool,
        params: &GenerateParams,
        on: &mut impl FnMut(GenEvent) -> bool,
    ) -> Result<Stats, String> {
        if prompt.is_empty() {
            return Err("leerer Prompt".into());
        }
        if prompt.len() >= self.cache.capacity {
            return Err(format!(
                "Prompt hat {} Tokens, der Kontext nur {}; Verlauf kürzen oder mehr Kontext einstellen",
                prompt.len(),
                self.cache.capacity
            ));
        }
        // Gemeinsamen Anfang mit dem letzten Aufruf wiederverwenden.
        let mut reuse = self.cached.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        if reuse == prompt.len() {
            reuse -= 1;
        }
        self.cache.truncate(reuse, &self.model.cfg);
        self.cached.truncate(reuse);

        let t0 = Instant::now();
        let logits = self.model.forward(&prompt[reuse..], &mut self.cache, false);
        let mut logits = match logits {
            Ok(l) => l,
            Err(e) => {
                // Der Cache ist in unbekanntem Zustand: lieber leeren.
                self.cache.truncate(0, &self.model.cfg);
                self.cached.clear();
                return Err(e);
            }
        };
        self.cached.extend_from_slice(&prompt[reuse..]);
        let prompt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if !on(GenEvent::PromptDone) {
            return Ok(Stats {
                prompt_tokens: prompt.len(),
                reused_tokens: reuse,
                completion_tokens: 0,
                prompt_ms,
                generate_ms: 0.0,
                stop: StopReason::Cancelled,
            });
        }

        let mut sampler = Sampler::new(params.sampler.clone());
        let mut text = TextStream::new(in_thinking);
        let mut history: Vec<u32> = prompt.to_vec();
        let max = params.max_tokens.unwrap_or(usize::MAX);
        let t1 = Instant::now();
        let mut produced = 0;
        let stop = loop {
            let tok = sampler.sample(&logits, &history);
            if self.tokenizer.is_eog(tok) {
                break StopReason::Stop;
            }
            produced += 1;
            history.push(tok);
            if !self.tokenizer.is_control(tok) {
                for ev in text.push(&self.tokenizer.token_bytes(tok)) {
                    if !on(ev) {
                        return Ok(self.stats(prompt.len(), reuse, produced, prompt_ms, t1, StopReason::Cancelled));
                    }
                }
            }
            if produced >= max {
                break StopReason::Length;
            }
            if self.cache.len + 1 >= self.cache.capacity {
                break StopReason::ContextFull;
            }
            logits = self.model.forward(&[tok], &mut self.cache, false)?;
            self.cached.push(tok);
        };
        for ev in text.finish() {
            on(ev);
        }
        Ok(self.stats(prompt.len(), reuse, produced, prompt_ms, t1, stop))
    }

    fn stats(&self, prompt: usize, reuse: usize, produced: usize, prompt_ms: f64, t1: Instant, stop: StopReason) -> Stats {
        Stats {
            prompt_tokens: prompt,
            reused_tokens: reuse,
            completion_tokens: produced,
            prompt_ms,
            generate_ms: t1.elapsed().as_secs_f64() * 1000.0,
            stop,
        }
    }
}

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

/// Macht aus Token-Bytes gültigen UTF-8-Text und trennt `<think>…</think>`
/// von der eigentlichen Antwort.
struct TextStream {
    bytes: Vec<u8>,
    pending: String,
    thinking: bool,
    /// Noch nichts von der Antwort ausgegeben (führenden Leerraum schlucken).
    content_started: bool,
    /// Ein `<think>` am Anfang ist noch möglich.
    may_open: bool,
}

impl TextStream {
    fn new(in_thinking: bool) -> Self {
        Self { bytes: Vec::new(), pending: String::new(), thinking: in_thinking, content_started: false, may_open: !in_thinking }
    }

    fn push(&mut self, b: &[u8]) -> Vec<GenEvent> {
        self.bytes.extend_from_slice(b);
        let valid = match std::str::from_utf8(&self.bytes) {
            Ok(s) => s.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            // Ungültige Folge: verlustbehaftet übernehmen statt hängen zu bleiben.
            Err(_) => {
                let s = String::from_utf8_lossy(&self.bytes).into_owned();
                self.bytes.clear();
                self.pending.push_str(&s);
                return self.drain(false);
            }
        };
        let s = std::str::from_utf8(&self.bytes[..valid]).unwrap().to_string();
        self.bytes.drain(..valid);
        self.pending.push_str(&s);
        self.drain(false)
    }

    fn finish(&mut self) -> Vec<GenEvent> {
        if !self.bytes.is_empty() {
            let s = String::from_utf8_lossy(&self.bytes).into_owned();
            self.bytes.clear();
            self.pending.push_str(&s);
        }
        self.drain(true)
    }

    fn drain(&mut self, last: bool) -> Vec<GenEvent> {
        let mut out = Vec::new();
        loop {
            if self.thinking {
                if let Some(i) = self.pending.find(CLOSE) {
                    let r = self.pending[..i].to_string();
                    if !r.is_empty() {
                        out.push(GenEvent::Reasoning(r));
                    }
                    self.pending.drain(..i + CLOSE.len());
                    self.thinking = false;
                    continue;
                }
                let keep = if last { 0 } else { partial_suffix(&self.pending, CLOSE) };
                let cut = self.pending.len() - keep;
                if cut > 0 {
                    out.push(GenEvent::Reasoning(self.pending[..cut].to_string()));
                    self.pending.drain(..cut);
                }
                break;
            }
            if !self.content_started {
                let trimmed = self.pending.trim_start().len();
                self.pending.drain(..self.pending.len() - trimmed);
                if self.pending.is_empty() {
                    break;
                }
                if self.may_open {
                    if self.pending.starts_with(OPEN) {
                        self.pending.drain(..OPEN.len());
                        self.thinking = true;
                        self.may_open = false;
                        continue;
                    }
                    if OPEN.starts_with(self.pending.as_str()) && !last {
                        break;
                    }
                    self.may_open = false;
                }
            }
            if !self.pending.is_empty() {
                self.content_started = true;
                out.push(GenEvent::Content(std::mem::take(&mut self.pending)));
            }
            break;
        }
        out
    }
}

/// Länge des längsten Endes von `s`, das ein echter Anfang von `tag` ist.
fn partial_suffix(s: &str, tag: &str) -> usize {
    (1..tag.len()).rev().find(|&n| s.len() >= n && s.is_char_boundary(s.len() - n) && tag.starts_with(&s[s.len() - n..])).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(chunks: &[&str], in_thinking: bool) -> (String, String) {
        let mut t = TextStream::new(in_thinking);
        let mut evs = Vec::new();
        for c in chunks {
            evs.extend(t.push(c.as_bytes()));
        }
        evs.extend(t.finish());
        let mut r = String::new();
        let mut c = String::new();
        for e in evs {
            match e {
                GenEvent::Reasoning(s) => r.push_str(&s),
                GenEvent::Content(s) => c.push_str(&s),
                _ => {}
            }
        }
        (r, c)
    }

    #[test]
    fn splits_thinking() {
        assert_eq!(run(&["<th", "ink>\nHmm", " ok</th", "ink>\n\nAntwort"], false), ("\nHmm ok".into(), "Antwort".into()));
        assert_eq!(run(&["Denke", "</think>", "Ja"], true), ("Denke".into(), "Ja".into()));
        assert_eq!(run(&[" Hallo <think> x"], false), ("".into(), "Hallo <think> x".into()));
    }

    #[test]
    fn holds_back_partial_utf8() {
        let mut t = TextStream::new(false);
        let ü = "ü".as_bytes();
        assert!(t.push(&ü[..1]).is_empty());
        assert_eq!(t.push(&ü[1..]), vec![GenEvent::Content("ü".into())]);
    }
}
