//! Tokenizer aus den GGUF-Metadaten: Byte-BPE (GPT-2-Stil: Qwen, Llama 3 …)
//! und SentencePiece (Llama 2, Mistral, Gemma, Phi-3).
//!
//! Text wird in Abschnitte zerlegt, die Sondertokens enthalten dürfen (die
//! Chat-Vorlage) oder nicht (was der Nutzer schreibt). So kann niemand mit
//! `<|im_end|>` im eigenen Text die Rollen im Prompt verfälschen.

use crate::gguf::GgufFile;
use crate::unicode_tables::{LETTER, MARK, NUMBER, RANGES};
use std::collections::HashMap;

const TYPE_NORMAL: u8 = 1;
const TYPE_UNKNOWN: u8 = 2;
const TYPE_CONTROL: u8 = 3;
const TYPE_USER_DEFINED: u8 = 4;
const TYPE_BYTE: u8 = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Byte-Level-BPE mit Merges (tokenizer.ggml.model = gpt2).
    Bpe,
    /// SentencePiece mit Scores und Byte-Fallback (tokenizer.ggml.model = llama).
    Spm,
}

/// Vorzerlegung des Textes vor dem BPE (entspricht `tokenizer.ggml.pre`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pre {
    /// Llama 3: Zahlen in Gruppen bis 3 Ziffern.
    Llama3,
    /// Qwen 2/3: jede Ziffer einzeln.
    Qwen2,
    /// Qwen 3.5: wie Qwen 2, Markierungszeichen gehören zum Wort.
    Qwen35,
    /// Mistral Nemo/Small (Tekken): Wörter brechen an Großbuchstaben, jede Ziffer einzeln.
    Tekken,
    /// Wie GPT-2, aber jede Ziffer einzeln (SmolLM, Command-R, StarCoder, CodeShell …).
    Gpt2Digits,
    /// GPT-2 und alles Unbekannte.
    Gpt2,
}

/// Ein Stück Text für den Tokenizer.
pub struct Segment<'a> {
    pub text: &'a str,
    /// Sondertokens im Text erkennen (nur für die Chat-Vorlage).
    pub special: bool,
}

pub struct Tokenizer {
    pub kind: Kind,
    pub pre: Pre,
    /// Name einer Vorzerlegung, die die Engine nicht kennt und deshalb wie
    /// GPT-2 behandelt. Die Tokens können dann leicht von denen des Trainings
    /// abweichen; wer das Modell lädt, sollte das melden.
    pub pre_unknown: Option<String>,
    tokens: Vec<String>,
    types: Vec<u8>,
    scores: Vec<f32>,
    to_id: HashMap<String, u32>,
    /// BPE: (links, rechts) → (Rang, neues Token).
    merges: HashMap<(u32, u32), (u32, u32)>,
    ignore_merges: bool,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    /// SPM: Byte-Fallback-Tokens `<0xXX>`.
    byte_tokens: [Option<u32>; 256],
    /// Sondertokens nach Länge absteigend.
    specials: Vec<(String, u32)>,
    pub bos: Option<u32>,
    pub add_bos: bool,
    pub eos: Option<u32>,
    /// Das Modell will am Ende ein EOS-Token (z. B. Embedding-Modelle mit Last-Token-Pooling).
    pub add_eos: bool,
    add_space_prefix: bool,
    /// Tokens, bei denen die Antwort endet.
    pub eog: Vec<u32>,
    pub unk: Option<u32>,
}

impl Tokenizer {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let model = g.str("tokenizer.ggml.model").ok_or("tokenizer.ggml.model fehlt: kein Tokenizer in der Datei")?;
        let kind = match model {
            "gpt2" => Kind::Bpe,
            "llama" => Kind::Spm,
            other => return Err(format!("Tokenizer-Typ {other:?} wird von der eigenen Engine noch nicht unterstützt")),
        };
        let tokens: Vec<String> = g.strings("tokenizer.ggml.tokens").ok_or("tokenizer.ggml.tokens fehlt")?.to_vec();
        let n = tokens.len();
        let types: Vec<u8> = match g.numbers("tokenizer.ggml.token_type") {
            Some(t) if t.len() == n => t.iter().map(|&v| v as u8).collect(),
            _ => vec![TYPE_NORMAL; n],
        };
        let scores: Vec<f32> = match g.numbers("tokenizer.ggml.scores") {
            Some(s) if s.len() == n => s.iter().map(|&v| v as f32).collect(),
            _ => vec![0.0; n],
        };
        let mut to_id = HashMap::with_capacity(n);
        for (i, t) in tokens.iter().enumerate() {
            to_id.entry(t.clone()).or_insert(i as u32);
        }

        let pre_name = g.str("tokenizer.ggml.pre").unwrap_or("default");
        let pre = match pre_name {
            "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "lfm2" | "smaug-bpe" => Pre::Llama3,
            "qwen2" | "deepseek-r1-qwen" | "stablelm2" | "hunyuan" => Pre::Qwen2,
            "qwen35" => Pre::Qwen35,
            "tekken" | "pixtral" => Pre::Tekken,
            "smollm" | "starcoder" | "refact" | "command-r" | "codeshell" | "exaone" | "minerva-7b" | "mellum2" => {
                Pre::Gpt2Digits
            }
            _ => Pre::Gpt2,
        };
        const GPT2_NAMES: [&str; 9] = ["default", "gpt-2", "gpt2", "phi-2", "jina-es", "jina-de", "mpt", "olmo", "jais"];
        let pre_unknown =
            (kind == Kind::Bpe && pre == Pre::Gpt2 && !GPT2_NAMES.contains(&pre_name)).then(|| pre_name.to_string());
        let ignore_merges = matches!(pre_name, "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "lfm2" | "tekken" | "pixtral");

        let (byte_to_char, char_to_byte) = byte_unicode_map();
        let mut merges = HashMap::new();
        if kind == Kind::Bpe {
            let list = g.strings("tokenizer.ggml.merges").ok_or("tokenizer.ggml.merges fehlt")?;
            for (rank, m) in list.iter().enumerate() {
                let Some((a, b)) = m.split_once(' ') else { continue };
                let (Some(&ia), Some(&ib)) = (to_id.get(a), to_id.get(b)) else { continue };
                let Some(&ic) = to_id.get(&format!("{a}{b}")) else { continue };
                merges.entry((ia, ib)).or_insert((rank as u32, ic));
            }
        }

        let mut byte_tokens = [None; 256];
        if kind == Kind::Spm {
            for (b, slot) in byte_tokens.iter_mut().enumerate() {
                *slot = to_id.get(&format!("<0x{b:02X}>")).copied();
            }
        }

        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, t)| !t.is_empty() && matches!(types[*i], TYPE_CONTROL | TYPE_USER_DEFINED | TYPE_UNKNOWN))
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        specials.sort_by_key(|s| std::cmp::Reverse(s.0.len()));

        let id = |k: &str| g.u64(k).map(|v| v as u32).filter(|&v| (v as usize) < n);
        let bos = id("tokenizer.ggml.bos_token_id");
        let add_bos = g.bool("tokenizer.ggml.add_bos_token").unwrap_or(kind == Kind::Spm || pre == Pre::Llama3) && bos.is_some();
        let eos = id("tokenizer.ggml.eos_token_id");
        let add_eos = g.bool("tokenizer.ggml.add_eos_token").unwrap_or(false) && eos.is_some();
        let add_space_prefix = g.bool("tokenizer.ggml.add_space_prefix").unwrap_or(kind == Kind::Spm);

        let mut eog: Vec<u32> = ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"]
            .iter()
            .filter_map(|k| id(k))
            .collect();
        const END_TEXTS: [&str; 12] = [
            "<|eot_id|>",
            "<|im_end|>",
            "<|end|>",
            "<end_of_turn>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "<EOT>",
            "<|return|>",
            "<|eom_id|>",
            "<｜end▁of▁sentence｜>",
            "<turn|>",
            "</s>",
        ];
        for t in END_TEXTS {
            if let Some(&i) = to_id.get(t) {
                if matches!(types[i as usize], TYPE_CONTROL | TYPE_USER_DEFINED) && !eog.contains(&i) {
                    eog.push(i);
                }
            }
        }
        let unk = id("tokenizer.ggml.unknown_token_id");

        Ok(Tokenizer {
            kind,
            pre,
            pre_unknown,
            tokens,
            types,
            scores,
            to_id,
            merges,
            ignore_merges,
            byte_to_char,
            char_to_byte,
            byte_tokens,
            specials,
            bos,
            add_bos,
            eos,
            add_eos,
            add_space_prefix,
            eog,
            unk,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_text(&self, id: u32) -> &str {
        self.tokens.get(id as usize).map(String::as_str).unwrap_or("")
    }

    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.to_id.get(text).copied()
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.types.get(id as usize) == Some(&TYPE_CONTROL)
    }

    pub fn is_eog(&self, id: u32) -> bool {
        self.eog.contains(&id)
    }

    /// Tokenisiert Abschnitte; `add_bos` setzt (falls das Modell es will) das BOS-Token vorn hin.
    pub fn encode(&self, segments: &[Segment], add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        let mut prev_special = true;
        if add_bos && self.add_bos {
            if let Some(b) = self.bos {
                out.push(b);
            }
        }
        for seg in segments {
            let pieces: Vec<Result<u32, &str>> =
                if seg.special { self.split_special(seg.text) } else { vec![Err(seg.text)] };
            for p in pieces {
                match p {
                    Ok(id) => {
                        out.push(id);
                        prev_special = true;
                    }
                    Err("") => {}
                    Err(text) => {
                        match self.kind {
                            Kind::Bpe => self.bpe(text, &mut out),
                            Kind::Spm => {
                                let mut t = String::with_capacity(text.len() + 3);
                                if self.add_space_prefix && prev_special {
                                    t.push(' ');
                                }
                                t.push_str(text);
                                self.spm(&t.replace(' ', "\u{2581}"), &mut out);
                            }
                        }
                        prev_special = false;
                    }
                }
            }
        }
        out
    }

    /// Einfacher Text ohne Sondertokens.
    pub fn encode_plain(&self, text: &str, add_bos: bool) -> Vec<u32> {
        self.encode(&[Segment { text, special: false }], add_bos)
    }

    fn split_special<'a>(&self, text: &'a str) -> Vec<Result<u32, &'a str>> {
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut start = 0;
        let mut i = 0;
        while i < bytes.len() {
            if !text.is_char_boundary(i) {
                i += 1;
                continue;
            }
            let hit = self.specials.iter().find(|(s, _)| bytes[i..].starts_with(s.as_bytes()));
            match hit {
                Some((s, id)) => {
                    if start < i {
                        out.push(Err(&text[start..i]));
                    }
                    out.push(Ok(*id));
                    i += s.len();
                    start = i;
                }
                None => i += 1,
            }
        }
        if start < bytes.len() {
            out.push(Err(&text[start..]));
        }
        out
    }

    fn bpe(&self, text: &str, out: &mut Vec<u32>) {
        for word in pre_split(text, self.pre) {
            let mapped: String = word.bytes().map(|b| self.byte_to_char[b as usize]).collect();
            if self.ignore_merges {
                if let Some(&id) = self.to_id.get(&mapped) {
                    out.push(id);
                    continue;
                }
            }
            let mut syms: Vec<u32> = Vec::with_capacity(mapped.len());
            for c in mapped.chars() {
                let mut buf = [0u8; 4];
                match self.to_id.get(c.encode_utf8(&mut buf) as &str) {
                    Some(&id) => syms.push(id),
                    None => {
                        if let Some(u) = self.unk {
                            syms.push(u);
                        }
                    }
                }
            }
            loop {
                let mut best: Option<(usize, u32, u32)> = None;
                for i in 0..syms.len().saturating_sub(1) {
                    if let Some(&(rank, id)) = self.merges.get(&(syms[i], syms[i + 1])) {
                        if best.is_none_or(|(_, r, _)| rank < r) {
                            best = Some((i, rank, id));
                        }
                    }
                }
                let Some((i, _, id)) = best else { break };
                syms[i] = id;
                syms.remove(i + 1);
            }
            out.extend_from_slice(&syms);
        }
    }

    fn spm(&self, text: &str, out: &mut Vec<u32>) {
        // Symbole: zunächst einzelne Zeichen; dann die Paare mit dem höchsten
        // Score zusammenlegen, solange das Ergebnis ein Token ist.
        struct Sym {
            start: usize,
            len: usize,
            prev: isize,
            next: isize,
        }
        let mut syms: Vec<Sym> = Vec::new();
        for (i, (pos, c)) in text.char_indices().enumerate() {
            syms.push(Sym { start: pos, len: c.len_utf8(), prev: i as isize - 1, next: i as isize + 1 });
        }
        if syms.is_empty() {
            return;
        }
        let last = syms.len() - 1;
        syms[last].next = -1;

        use std::cmp::Ordering;
        #[derive(PartialEq)]
        struct Bigram {
            left: usize,
            right: usize,
            score: f32,
            size: usize,
        }
        impl Eq for Bigram {}
        impl PartialOrd for Bigram {
            fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Bigram {
            fn cmp(&self, o: &Self) -> Ordering {
                // Höherer Score zuerst, bei Gleichstand der weiter links liegende.
                self.score.partial_cmp(&o.score).unwrap_or(Ordering::Equal).then(o.left.cmp(&self.left))
            }
        }
        let mut queue = std::collections::BinaryHeap::new();
        let try_add = |l: isize, r: isize, syms: &Vec<Sym>, queue: &mut std::collections::BinaryHeap<Bigram>| {
            if l < 0 || r < 0 {
                return;
            }
            let (l, r) = (l as usize, r as usize);
            let s = &text[syms[l].start..syms[r].start + syms[r].len];
            if let Some(&id) = self.to_id.get(s) {
                queue.push(Bigram { left: l, right: r, score: self.scores[id as usize], size: s.len() });
            }
        };
        for i in 1..syms.len() {
            try_add(i as isize - 1, i as isize, &syms, &mut queue);
        }
        while let Some(b) = queue.pop() {
            if syms[b.left].len == 0 || syms[b.right].len == 0 || syms[b.left].len + syms[b.right].len != b.size {
                continue;
            }
            syms[b.left].len += syms[b.right].len;
            syms[b.right].len = 0;
            let next = syms[b.right].next;
            syms[b.left].next = next;
            if next >= 0 {
                syms[next as usize].prev = b.left as isize;
            }
            let prev = syms[b.left].prev;
            try_add(prev, b.left as isize, &syms, &mut queue);
            try_add(b.left as isize, next, &syms, &mut queue);
        }
        // Zusammengelegte Symbole sind immer Tokens; übrig bleiben höchstens
        // einzelne Zeichen ohne Token, die als Bytes kodiert werden.
        let mut i: isize = 0;
        while i != -1 {
            let sym = &syms[i as usize];
            let s = &text[sym.start..sym.start + sym.len];
            match self.to_id.get(s) {
                Some(&id) => out.push(id),
                None => {
                    for b in s.bytes() {
                        if let Some(id) = self.byte_tokens[b as usize].or(self.unk) {
                            out.push(id);
                        }
                    }
                }
            }
            i = sym.next;
        }
    }

    /// Bytes eines Tokens (Steuertokens liefern ihren Text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(text) = self.tokens.get(id as usize) else { return Vec::new() };
        let ty = self.types[id as usize];
        match self.kind {
            Kind::Bpe => {
                if matches!(ty, TYPE_CONTROL | TYPE_USER_DEFINED) {
                    return text.as_bytes().to_vec();
                }
                let mut out = Vec::with_capacity(text.len());
                for c in text.chars() {
                    match self.char_to_byte.get(&c) {
                        Some(&b) => out.push(b),
                        None => {
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
                out
            }
            Kind::Spm => {
                if ty == TYPE_BYTE {
                    if let Some(h) = text.strip_prefix("<0x").and_then(|t| t.strip_suffix('>')) {
                        if let Ok(b) = u8::from_str_radix(h, 16) {
                            return vec![b];
                        }
                    }
                }
                if ty == TYPE_UNKNOWN {
                    return " \u{2047} ".as_bytes().to_vec();
                }
                text.replace('\u{2581}', " ").into_bytes()
            }
        }
    }

    /// Text einer Tokenfolge (für Tests und Anzeigen).
    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.token_bytes(i)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// GPT-2-Zuordnung von Bytes zu druckbaren Zeichen.
fn byte_unicode_map() -> ([char; 256], HashMap<char, u8>) {
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::new();
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        let c = if printable {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
        b2c[b as usize] = c;
        c2b.insert(c, b as u8);
    }
    (b2c, c2b)
}

fn category(c: char) -> u8 {
    let cp = c as u32;
    if cp < 0x80 {
        return if c.is_ascii_alphabetic() {
            LETTER
        } else if c.is_ascii_digit() {
            NUMBER
        } else {
            0
        };
    }
    match RANGES.binary_search_by(|&(a, b, _)| {
        if cp < a {
            std::cmp::Ordering::Greater
        } else if cp > b {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Equal
        }
    }) {
        Ok(i) => RANGES[i].2,
        Err(_) => 0,
    }
}

/// Zerlegt Text so, wie es der reguläre Ausdruck des Tokenizers täte.
pub fn pre_split(text: &str, pre: Pre) -> Vec<&str> {
    if pre != Pre::Gpt2Digits {
        return pre_split_one(text, pre);
    }
    // Erst jede Ziffer für sich abtrennen, dann die Stücke dazwischen wie GPT-2.
    let mut out = Vec::new();
    let mut start = 0;
    for (pos, c) in text.char_indices() {
        if category(c) == NUMBER {
            if start < pos {
                out.extend(pre_split_one(&text[start..pos], Pre::Gpt2));
            }
            start = pos + c.len_utf8();
            out.push(&text[pos..start]);
        }
    }
    if start < text.len() {
        out.extend(pre_split_one(&text[start..], Pre::Gpt2));
    }
    out
}

fn pre_split_one(text: &str, pre: Pre) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let cat: Vec<u8> = chars.iter().map(|&(_, c)| category(c)).collect();
    let is_letter = |i: usize| cat[i] == LETTER || (pre == Pre::Qwen35 && cat[i] == MARK);
    let is_num = |i: usize| cat[i] == NUMBER;
    let is_ws = |i: usize| chars[i].1.is_whitespace();
    let is_nl = |i: usize| chars[i].1 == '\r' || chars[i].1 == '\n';
    let byte_at = |i: usize| if i < n { chars[i].0 } else { text.len() };

    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        let c = chars[i].1;
        let lower = |k: usize| if k < n { chars[k].1.to_ascii_lowercase() } else { '\0' };
        let ci = pre != Pre::Gpt2;
        let mut end = None;
        let tekken = pre == Pre::Tekken;

        // Englische Verkürzungen: 's 't 're 've 'm 'll 'd
        if c == '\'' && i + 1 < n && !tekken {
            let (a, b) = if ci { (lower(i + 1), lower(i + 2)) } else { (chars[i + 1].1, if i + 2 < n { chars[i + 2].1 } else { '\0' }) };
            if matches!(a, 's' | 't' | 'm' | 'd') {
                end = Some(i + 2);
            } else if (a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l') {
                end = Some(i + 3);
            }
        }

        if end.is_none() {
            match pre {
                Pre::Gpt2 => {
                    // ' ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)'
                    let j = if c == ' ' && i + 1 < n { i + 1 } else { i };
                    if j < n && is_letter(j) {
                        let mut k = j;
                        while k < n && is_letter(k) {
                            k += 1;
                        }
                        end = Some(k);
                    } else if j < n && is_num(j) {
                        let mut k = j;
                        while k < n && is_num(k) {
                            k += 1;
                        }
                        end = Some(k);
                    } else if j < n && !is_ws(j) && !is_letter(j) && !is_num(j) {
                        let mut k = j;
                        while k < n && !is_ws(k) && !is_letter(k) && !is_num(k) {
                            k += 1;
                        }
                        end = Some(k);
                    }
                }
                Pre::Tekken => {
                    // Buchstaben und Markierungszeichen bilden Wörter; ein Wort
                    // ist "GROSS*klein+" oder "GROSS+klein*", davor höchstens ein
                    // Zeichen, das weder Buchstabe, Ziffer noch Zeilenende ist.
                    let lm = |k: usize| cat[k] == LETTER || cat[k] == MARK;
                    let up = |k: usize| lm(k) && !chars[k].1.is_ascii_lowercase();
                    let lo = |k: usize| lm(k) && !chars[k].1.is_ascii_uppercase();
                    let run = |from: usize, f: &dyn Fn(usize) -> bool| (from..n).take_while(|&k| f(k)).count();
                    let alt1 = |s: usize| {
                        let r1 = run(s, &up);
                        (0..=r1).rev().find_map(|k| match run(s + k, &lo) {
                            0 => None,
                            r2 => Some(s + k + r2),
                        })
                    };
                    let alt2 = |s: usize| match run(s, &up) {
                        0 => None,
                        r1 => Some(s + r1 + run(s + r1, &lo)),
                    };
                    let prefix = !is_nl(i) && cat[i] != LETTER && cat[i] != NUMBER && i + 1 < n;
                    end = prefix
                        .then(|| alt1(i + 1))
                        .flatten()
                        .or_else(|| alt1(i))
                        .or_else(|| prefix.then(|| alt2(i + 1)).flatten())
                        .or_else(|| alt2(i));
                    if end.is_none() && is_num(i) {
                        end = Some(i + 1);
                    }
                    if end.is_none() {
                        // ' ?[^\s\p{L}\p{N}]+[\r\n/]*'
                        let other = |k: usize| !is_ws(k) && cat[k] != LETTER && cat[k] != NUMBER;
                        let j = if c == ' ' { i + 1 } else { i };
                        if j < n && other(j) {
                            let mut k = j + run(j, &other);
                            while k < n && (is_nl(k) || chars[k].1 == '/') {
                                k += 1;
                            }
                            end = Some(k);
                        }
                    }
                    // \s*[\r\n]+
                    if end.is_none() && is_ws(i) {
                        let ws = run(i, &is_ws);
                        if let Some(l) = (i..i + ws).rev().find(|&k| is_nl(k)) {
                            end = Some(l + 1);
                        }
                    }
                }
                Pre::Gpt2Digits => unreachable!("wird vorher in Stücke ohne Ziffern zerlegt"),
                _ => {
                    // [^\r\n\p{L}\p{N}]?\p{L}+
                    if is_letter(i) {
                        let mut k = i;
                        while k < n && is_letter(k) {
                            k += 1;
                        }
                        end = Some(k);
                    } else if !is_nl(i) && !is_num(i) && i + 1 < n && is_letter(i + 1) {
                        let mut k = i + 1;
                        while k < n && is_letter(k) {
                            k += 1;
                        }
                        end = Some(k);
                    } else if is_num(i) {
                        // \p{N}{1,3} (Llama 3) oder \p{N} (Qwen)
                        let max = if pre == Pre::Llama3 { 3 } else { 1 };
                        let mut k = i;
                        while k < n && k - i < max && is_num(k) {
                            k += 1;
                        }
                        end = Some(k);
                    } else {
                        // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
                        let j = if c == ' ' { i + 1 } else { i };
                        if j < n && !is_ws(j) && !is_letter(j) && !is_num(j) {
                            let mut k = j;
                            while k < n && !is_ws(k) && !is_letter(k) && !is_num(k) {
                                k += 1;
                            }
                            while k < n && is_nl(k) {
                                k += 1;
                            }
                            end = Some(k);
                        }
                    }
                    // \s*[\r\n]+
                    if end.is_none() && is_ws(i) {
                        let mut k = i;
                        let mut last_nl = None;
                        while k < n && is_ws(k) {
                            if is_nl(k) {
                                last_nl = Some(k);
                            }
                            k += 1;
                        }
                        if let Some(l) = last_nl {
                            end = Some(l + 1);
                        }
                    }
                }
            }
        }

        // \s+(?!\S) und \s+
        if end.is_none() && is_ws(i) {
            let mut k = i;
            while k < n && is_ws(k) {
                k += 1;
            }
            if k < n && k - i > 1 {
                end = Some(k - 1);
            } else {
                end = Some(k);
            }
        }

        let e = end.unwrap_or(start + 1).max(start + 1);
        out.push(&text[byte_at(start)..byte_at(e)]);
        i = e;
    }
    out
}
