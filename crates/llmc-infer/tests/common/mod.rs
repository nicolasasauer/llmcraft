//! Winzige Testmodelle, im Test selbst erzeugt: GGUF-Schreiber und Gewichte
//! aus einem festen Zufallsgenerator. So brauchen die Tests keine großen
//! Dateien im Repository, und jede Plattform rechnet dasselbe Modell.
#![allow(dead_code)]

use std::path::PathBuf;

pub const D: usize = 64;
pub const LAYERS: usize = 2;
pub const HEADS: usize = 4;
pub const HEADS_KV: usize = 2;
pub const HEAD_DIM: usize = D / HEADS;
pub const FF: usize = 128;
pub const CTX: u32 = 128;
/// Kleiner als die Testfolge, damit das gleitende Fenster wirklich greift.
pub const WINDOW: u32 = 24;

/// Alle Varianten mit Referenz-Logits aus llama.cpp. `phi3-swa` trägt ein
/// Fenster in den Metadaten, das (wie bei llama.cpp) nicht angewandt werden darf.
pub const VARIANTS: [&str; 8] = ["llama", "qwen2", "qwen3", "phi3", "phi3-swa", "gemma", "gemma2", "gemma3"];

/// Die feste Tokenfolge der Referenz: länger als ein Rechenschritt (32) und als das Fenster.
pub fn golden_tokens(n_vocab: usize) -> Vec<u32> {
    let mut t = vec![1u32];
    t.extend((1..40u32).map(|i| 3 + (i * 37 + 11) % (n_vocab as u32 - 3)));
    t
}

pub fn vocab() -> Vec<(String, f32, i32)> {
    // (Text, Score, Typ): 2 = unbekannt, 3 = Steuertoken, 1 = normal
    let mut v = vec![("<unk>".to_string(), 0.0, 2), ("<s>".to_string(), 0.0, 3), ("</s>".to_string(), 0.0, 3)];
    v.push(("\u{2581}".to_string(), -1.0, 1));
    for (i, c) in ('a'..='z').enumerate() {
        v.push((c.to_string(), -2.0 - i as f32 * 0.01, 1));
    }
    v.push(("<|im_start|>".to_string(), 0.0, 3));
    v.push(("<|im_end|>".to_string(), 0.0, 3));
    v
}

struct Rng(u64);

impl Rng {
    /// Gleichverteilt in [-0.5, 0.5); nur Ganzzahlrechnung und eine exakte Division.
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
}

#[derive(Default)]
pub struct Gguf {
    kv: Vec<u8>,
    n_kv: u64,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

impl Gguf {
    fn key(&mut self, k: &str, ty: u32) {
        put_str(&mut self.kv, k);
        self.kv.extend_from_slice(&ty.to_le_bytes());
        self.n_kv += 1;
    }
    pub fn u32(&mut self, k: &str, v: u32) {
        self.key(k, 4);
        self.kv.extend_from_slice(&v.to_le_bytes());
    }
    pub fn f32(&mut self, k: &str, v: f32) {
        self.key(k, 6);
        self.kv.extend_from_slice(&v.to_le_bytes());
    }
    pub fn bool(&mut self, k: &str, v: bool) {
        self.key(k, 7);
        self.kv.push(v as u8);
    }
    pub fn str(&mut self, k: &str, v: &str) {
        self.key(k, 8);
        put_str(&mut self.kv, v);
    }
    pub fn strs(&mut self, k: &str, v: &[String]) {
        self.key(k, 9);
        self.kv.extend_from_slice(&8u32.to_le_bytes());
        self.kv.extend_from_slice(&(v.len() as u64).to_le_bytes());
        for s in v {
            put_str(&mut self.kv, s);
        }
    }
    pub fn f32s(&mut self, k: &str, v: &[f32]) {
        self.key(k, 9);
        self.kv.extend_from_slice(&6u32.to_le_bytes());
        self.kv.extend_from_slice(&(v.len() as u64).to_le_bytes());
        v.iter().for_each(|x| self.kv.extend_from_slice(&x.to_le_bytes()));
    }
    pub fn i32s(&mut self, k: &str, v: &[i32]) {
        self.key(k, 9);
        self.kv.extend_from_slice(&5u32.to_le_bytes());
        self.kv.extend_from_slice(&(v.len() as u64).to_le_bytes());
        v.iter().for_each(|x| self.kv.extend_from_slice(&x.to_le_bytes()));
    }
    /// F32-Tensor mit `rows` Zeilen zu `cols` Werten (`cols == 0`: Vektor).
    pub fn tensor(&mut self, name: &str, rows: usize, cols: usize, data: &[f32]) {
        let dims = if cols == 0 { vec![rows as u64] } else { vec![cols as u64, rows as u64] };
        assert_eq!(data.len(), rows * cols.max(1), "{name}");
        self.tensors.push((name.to_string(), dims, 0, data.iter().flat_map(|v| v.to_le_bytes()).collect()));
    }
    pub fn bytes(&self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.n_kv.to_le_bytes());
        out.extend_from_slice(&self.kv);
        let mut offset = 0u64;
        for (name, dims, ty, data) in &self.tensors {
            put_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|d| out.extend_from_slice(&d.to_le_bytes()));
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offset += (data.len() as u64).div_ceil(32) * 32;
        }
        for (_, _, _, data) in std::iter::once(&(String::new(), vec![], 0, vec![])).chain(&self.tensors) {
            out.extend_from_slice(data);
            out.resize(out.len().div_ceil(32) * 32, 0);
        }
        out
    }
}

/// Was an einem Testmodell absichtlich falsch sein soll.
#[derive(Default, Clone, Copy)]
pub struct Faults {
    /// Metadaten nennen eine andere Einbettungsbreite als die Gewichte.
    pub wrong_embedding_length: bool,
    /// Ein Bias, den die Rechnung nicht kennt.
    pub stray_bias: bool,
    /// Kontextlänge laut Metadaten.
    pub ctx: Option<u32>,
    /// Embedding-Modell: `{arch}.pooling_type` (wie in llama.cpp).
    pub pooling: Option<u32>,
    /// `{arch}.attention.causal`.
    pub causal: Option<bool>,
    /// `tokenizer.ggml.add_eos_token`.
    pub add_eos: bool,
}

pub fn tiny_model(variant: &str, faults: Faults) -> Vec<u8> {
    let arch = if variant == "phi3-swa" { "phi3" } else { variant };
    let gemma = arch.starts_with("gemma");
    let mut g = Gguf::default();
    let k = |s: &str| format!("{arch}.{s}");
    g.str("general.architecture", arch);
    g.str("general.name", "tiny-test");
    g.u32(&k("context_length"), faults.ctx.unwrap_or(CTX));
    g.u32(&k("embedding_length"), if faults.wrong_embedding_length { 2 * D as u32 } else { D as u32 });
    g.u32(&k("block_count"), LAYERS as u32);
    g.u32(&k("feed_forward_length"), FF as u32);
    g.u32(&k("attention.head_count"), HEADS as u32);
    g.u32(&k("attention.head_count_kv"), HEADS_KV as u32);
    g.f32(&k("attention.layer_norm_rms_epsilon"), 1e-5);
    g.f32(&k("rope.freq_base"), 10_000.0);
    g.u32(&k("rope.dimension_count"), HEAD_DIM as u32);
    if gemma {
        g.u32(&k("attention.key_length"), HEAD_DIM as u32);
        g.u32(&k("attention.value_length"), HEAD_DIM as u32);
    }
    if variant == "gemma2" {
        g.f32(&k("attn_logit_softcapping"), 50.0);
        g.f32(&k("final_logit_softcapping"), 30.0);
    }
    if let Some(p) = faults.pooling {
        g.u32(&k("pooling_type"), p);
    }
    if let Some(c) = faults.causal {
        g.bool(&k("attention.causal"), c);
    }
    if faults.add_eos {
        g.bool("tokenizer.ggml.add_eos_token", true);
    }
    if matches!(variant, "gemma2" | "gemma3" | "phi3-swa") {
        g.u32(&k("attention.sliding_window"), WINDOW);
    }
    let v = vocab();
    g.str("tokenizer.ggml.model", "llama");
    g.strs("tokenizer.ggml.tokens", &v.iter().map(|t| t.0.clone()).collect::<Vec<_>>());
    g.f32s("tokenizer.ggml.scores", &v.iter().map(|t| t.1).collect::<Vec<_>>());
    g.i32s("tokenizer.ggml.token_type", &v.iter().map(|t| t.2).collect::<Vec<_>>());
    g.u32("tokenizer.ggml.bos_token_id", 1);
    g.u32("tokenizer.ggml.eos_token_id", 2);
    g.u32("tokenizer.ggml.unknown_token_id", 0);
    g.bool("tokenizer.ggml.add_bos_token", true);
    g.str(
        "tokenizer.chat_template",
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n",
    );

    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut mat = |rows: usize, cols: usize, scale: f32| (0..rows * cols).map(|_| rng.next() * scale).collect::<Vec<f32>>();
    let nv = v.len();
    let (qd, kd) = (HEADS * HEAD_DIM, HEADS_KV * HEAD_DIM);
    let w = 0.35; // Gewichte
    let m = mat(nv, D, if gemma { 0.2 } else { 2.0 });
    g.tensor("token_embd.weight", nv, D, &m);
    let n = mat(D, 1, 0.4).iter().map(|x| 1.0 + x).collect::<Vec<_>>();
    g.tensor("output_norm.weight", D, 0, &n);
    if !gemma {
        let m = mat(nv, D, 0.6);
        g.tensor("output.weight", nv, D, &m);
    }
    for i in 0..LAYERS {
        let p = |s: &str| format!("blk.{i}.{s}");
        let norm = |g: &mut Gguf, name: &str, len: usize, mat: &mut dyn FnMut(usize, usize, f32) -> Vec<f32>| {
            let n = mat(len, 1, 0.4).iter().map(|x| 1.0 + x).collect::<Vec<_>>();
            g.tensor(&p(name), len, 0, &n);
        };
        norm(&mut g, "attn_norm.weight", D, &mut mat);
        if arch == "phi3" {
            let m = mat(qd + 2 * kd, D, w);
            g.tensor(&p("attn_qkv.weight"), qd + 2 * kd, D, &m);
        } else {
            for (name, rows) in [("attn_q.weight", qd), ("attn_k.weight", kd), ("attn_v.weight", kd)] {
                let m = mat(rows, D, w);
                g.tensor(&p(name), rows, D, &m);
            }
        }
        if arch == "qwen2" {
            for (name, len) in [("attn_q.bias", qd), ("attn_k.bias", kd), ("attn_v.bias", kd)] {
                let m = mat(len, 1, 0.5);
                g.tensor(&p(name), len, 0, &m);
            }
        }
        if matches!(arch, "qwen3" | "gemma3") {
            norm(&mut g, "attn_q_norm.weight", HEAD_DIM, &mut mat);
            norm(&mut g, "attn_k_norm.weight", HEAD_DIM, &mut mat);
        }
        let m = mat(D, qd, w);
        g.tensor(&p("attn_output.weight"), D, qd, &m);
        if faults.stray_bias && i == 0 {
            let m = mat(D, 1, 0.5);
            g.tensor(&p("attn_output.bias"), D, 0, &m);
        }
        if matches!(arch, "gemma2" | "gemma3") {
            norm(&mut g, "post_attention_norm.weight", D, &mut mat);
        }
        norm(&mut g, "ffn_norm.weight", D, &mut mat);
        if arch == "phi3" {
            let m = mat(2 * FF, D, w);
            g.tensor(&p("ffn_up.weight"), 2 * FF, D, &m);
        } else {
            for name in ["ffn_gate.weight", "ffn_up.weight"] {
                let m = mat(FF, D, w);
                g.tensor(&p(name), FF, D, &m);
            }
        }
        let m = mat(D, FF, w);
        g.tensor(&p("ffn_down.weight"), D, FF, &m);
        if matches!(arch, "gemma2" | "gemma3") {
            norm(&mut g, "post_ffw_norm.weight", D, &mut mat);
        }
    }
    g.bytes()
}

/// Eine Datei in einem eigenen temporären Ordner; räumt beim Wegwerfen auf.
pub struct TempFile(pub PathBuf);

impl TempFile {
    pub fn new(name: &str, bytes: &[u8]) -> Self {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!("llmc-infer-test-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
        std::fs::create_dir_all(&dir).expect("temporärer Ordner");
        let path = dir.join(name);
        std::fs::write(&path, bytes).expect("Testmodell schreiben");
        TempFile(path)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        if let Some(dir) = self.0.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

pub fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests").join("data")
}

pub fn read_f32(path: &std::path::Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
