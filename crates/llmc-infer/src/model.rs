//! Das Sprachmodell: Konfiguration aus den Metadaten, Gewichte aus der Datei
//! und die Vorwärtsrechnung eines Decoder-Transformers.
//!
//! Abgedeckt sind die verbreiteten dichten Architekturen: Llama (auch
//! Mistral, SmolLM …), Qwen 2/2.5/3, Phi-3 und Gemma 1/2/3.

use crate::gguf::{GgufFile, TensorRef};
use crate::ops::{gelu, matmul, rms_norm, rms_norm_rows, silu, softmax, QMatrix, Rope};
use crate::quant::{dequantize_row, Acts, GgmlType};
use rayon::prelude::*;
use std::path::Path;

/// Architekturen, die die eigene Engine rechnen kann.
pub const SUPPORTED_ARCHS: [&str; 8] = ["llama", "mistral", "qwen2", "qwen3", "phi3", "gemma", "gemma2", "gemma3"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Silu,
    Gelu,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub arch: String,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: Vec<usize>,
    pub head_dim_k: usize,
    pub head_dim_v: usize,
    pub n_ff: Vec<usize>,
    pub n_vocab: usize,
    pub eps: f32,
    pub rope_dims: usize,
    pub rope_base: f32,
    pub rope_freq_scale: f32,
    pub rope_base_swa: f32,
    pub rope_freq_scale_swa: f32,
    pub rope_neox: bool,
    pub ctx_train: usize,
    pub embed_scale: Option<f32>,
    pub act: Act,
    pub attn_scale: f32,
    pub attn_softcap: Option<f32>,
    pub final_softcap: Option<f32>,
    pub swa_window: Option<usize>,
    pub swa_layers: Vec<bool>,
}

impl Config {
    fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let arch = g.str("general.architecture").ok_or("general.architecture fehlt")?.to_string();
        if !SUPPORTED_ARCHS.contains(&arch.as_str()) {
            return Err(format!(
                "Architektur {arch:?} kann die eigene Engine noch nicht rechnen (unterstützt: {})",
                SUPPORTED_ARCHS.join(", ")
            ));
        }
        let k = |key: &str| format!("{arch}.{key}");
        let req = |key: &str| g.u64(&k(key)).map(|v| v as usize).ok_or_else(|| format!("{} fehlt", k(key)));
        let n_embd = req("embedding_length")?;
        let n_layer = req("block_count")?;
        let n_head = req("attention.head_count")?;
        let n_head_kv = g.per_layer(&k("attention.head_count_kv"), n_layer).unwrap_or_else(|| vec![n_head; n_layer]);
        let n_ff = g.per_layer(&k("feed_forward_length"), n_layer).ok_or_else(|| format!("{} fehlt", k("feed_forward_length")))?;
        let head_dim_k = g.u64(&k("attention.key_length")).map(|v| v as usize).unwrap_or(n_embd / n_head);
        let head_dim_v = g.u64(&k("attention.value_length")).map(|v| v as usize).unwrap_or(head_dim_k);
        let eps = g.f64(&k("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5) as f32;
        let rope_dims = g.u64(&k("rope.dimension_count")).map(|v| v as usize).unwrap_or(head_dim_k);
        let rope_base = g.f64(&k("rope.freq_base")).unwrap_or(10_000.0) as f32;
        let gemma2 = arch == "gemma2";
        // Gemma 2 dreht in Fensterschichten wie überall, Gemma 3 dort mit eigener Basis (wie llama.cpp).
        let rope_base_swa = g.f64(&k("rope.freq_base_swa")).map(|v| v as f32).unwrap_or(if gemma2 { rope_base } else { 10_000.0 });
        let scaling = g.str(&k("rope.scaling.type")).unwrap_or("none");
        let factor = g.f64(&k("rope.scaling.factor")).or_else(|| g.f64(&k("rope.scale_linear"))).unwrap_or(1.0);
        let rope_freq_scale = match scaling {
            "linear" | "none" if factor > 0.0 => 1.0 / factor as f32,
            "yarn" | "longrope" => return Err(format!("RoPE-Skalierung {scaling:?} wird noch nicht unterstützt")),
            _ => 1.0,
        };
        let rope_freq_scale_swa = if gemma2 { rope_freq_scale } else { 1.0 };
        let ctx_train = g.u64(&k("context_length")).unwrap_or(4096) as usize;
        if n_embd == 0 || n_layer == 0 || n_head == 0 || head_dim_k == 0 || head_dim_v == 0 {
            return Err("Modellgrößen in den Metadaten sind null".into());
        }
        if n_head_kv.iter().any(|&h| h == 0 || !n_head.is_multiple_of(h)) {
            return Err(format!("{} passt nicht zu {} Köpfen", k("attention.head_count_kv"), n_head));
        }
        if rope_dims == 0 || !rope_dims.is_multiple_of(2) || rope_dims > head_dim_k {
            return Err(format!("{} = {rope_dims} passt nicht zur Kopfbreite {head_dim_k}", k("rope.dimension_count")));
        }
        if !(eps.is_finite() && rope_base.is_finite() && rope_base > 0.0 && rope_base_swa > 0.0) {
            return Err("Normierungs- oder RoPE-Werte in den Metadaten sind ungültig".into());
        }
        let gemma = arch.starts_with("gemma");
        let rope_neox = arch != "llama" && arch != "mistral";

        // Gemma 2/3: 27B skaliert mit der Einbettungsbreite statt der Kopfbreite.
        let big_gemma = (arch == "gemma2" && n_layer == 46) || (arch == "gemma3" && n_layer == 62);
        let attn_scale = if big_gemma {
            1.0 / ((n_embd / n_head) as f32).sqrt()
        } else {
            1.0 / (head_dim_k as f32).sqrt()
        };

        // Phi-3: Die Dateien tragen ein Fenster, das llama.cpp bewusst nicht anwendet
        // (die Angabe der Konverter ist unzuverlässig). Gemma 2: Vorgabe 4096.
        let swa_window = match arch.as_str() {
            "phi3" => None,
            _ => g
                .u64(&k("attention.sliding_window"))
                .map(|v| v as usize)
                .or(gemma2.then_some(4096))
                .filter(|&w| w > 0),
        };
        let mut swa_layers = vec![false; n_layer];
        if let Some(_w) = swa_window {
            let pattern = match arch.as_str() {
                "gemma2" => Some(2),
                "gemma3" => Some(6),
                _ => None,
            };
            let pattern = g.u64(&k("attention.sliding_window_pattern")).map(|v| v as usize).or(pattern);
            match g.numbers(&k("attention.sliding_window_pattern")) {
                Some(arr) if arr.len() == n_layer => {
                    for (i, &v) in arr.iter().enumerate() {
                        swa_layers[i] = v != 0.0;
                    }
                }
                _ => {
                    if let Some(p) = pattern {
                        for (i, s) in swa_layers.iter_mut().enumerate() {
                            *s = p == 0 || i % p < p - 1;
                        }
                    } else {
                        swa_layers.fill(true);
                    }
                }
            }
        }

        Ok(Config {
            n_embd,
            n_layer,
            n_head,
            n_head_kv,
            head_dim_k,
            head_dim_v,
            n_ff,
            n_vocab: 0,
            eps,
            rope_dims,
            rope_base,
            rope_freq_scale,
            rope_base_swa,
            rope_freq_scale_swa,
            rope_neox,
            ctx_train,
            embed_scale: gemma.then(|| (n_embd as f32).sqrt()),
            act: if gemma { Act::Gelu } else { Act::Silu },
            attn_scale,
            // Gemma 2 hat die Deckelung auch dann, wenn die Schlüssel fehlen (Vorgaben wie llama.cpp).
            attn_softcap: gemma2
                .then(|| g.f64(&k("attn_logit_softcapping")).map(|v| v as f32).unwrap_or(50.0))
                .filter(|&v| v > 0.0),
            final_softcap: g
                .f64(&k("final_logit_softcapping"))
                .map(|v| v as f32)
                .or(gemma2.then_some(30.0))
                .filter(|&v| v > 0.0),
            swa_window,
            swa_layers,
            arch,
        })
    }

    /// KV-Cache-Bytes pro Token (f32-Cache).
    pub fn kv_bytes_per_token(&self) -> usize {
        self.n_head_kv.iter().map(|&h| h * (self.head_dim_k + self.head_dim_v) * 4).sum()
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: Option<TensorRef>,
    wk: Option<TensorRef>,
    wv: Option<TensorRef>,
    wqkv: Option<TensorRef>,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    wo: TensorRef,
    post_attn_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    gate: Option<TensorRef>,
    up: TensorRef,
    down: TensorRef,
    post_ffn_norm: Option<Vec<f32>>,
}

pub struct Model {
    pub file: GgufFile,
    pub cfg: Config,
    tok_embd: TensorRef,
    output: TensorRef,
    output_norm: Vec<f32>,
    rope_factors: Option<Vec<f32>>,
    layers: Vec<Layer>,
}

/// Zwischenspeicher für Schlüssel und Werte aller bisherigen Tokens.
pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// Anzahl der Tokens im Cache.
    pub len: usize,
    /// Höchstens so viele Tokens.
    pub capacity: usize,
}

impl KvCache {
    /// Wirft alles ab Position `n` weg (für das Wiederverwenden eines Präfixes).
    pub fn truncate(&mut self, n: usize, cfg: &Config) {
        if n >= self.len {
            return;
        }
        for l in 0..self.k.len() {
            self.k[l].truncate(n * cfg.n_head_kv[l] * cfg.head_dim_k);
            self.v[l].truncate(n * cfg.n_head_kv[l] * cfg.head_dim_v);
        }
        self.len = n;
    }

    pub fn bytes(&self) -> usize {
        self.k.iter().chain(&self.v).map(|v| v.capacity() * 4).sum()
    }
}

/// Tokens pro Rechenschritt beim Einlesen des Prompts.
const BATCH: usize = 32;

/// Was ein Rechenschritt zurückgeben soll.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Want {
    /// Nichts (nur den Cache füllen).
    Nothing,
    /// Logits des letzten Tokens.
    LastLogits,
    /// Logits aller Tokens.
    AllLogits,
    /// Verborgene Zustände aller Tokens nach der letzten Normierung, ohne
    /// Ausgabematrix (wie `result_norm` in llama.cpp; Grundlage der Embeddings).
    Hidden,
}

impl Model {
    pub fn load(path: &Path) -> Result<Self, String> {
        crate::f16::warm_up();
        let file = GgufFile::open(path)?;
        let mut cfg = Config::from_gguf(&file)?;

        let t = |name: &str| -> Result<TensorRef, String> {
            match file.tensors.get(name) {
                Some(t) => Ok(t.clone()),
                None => match file.unsupported.iter().find(|(n, _)| n == name) {
                    Some((_, ty)) => Err(format!(
                        "Tensor {name} hat den Typ {ty}, den die eigene Engine noch nicht kann; \
                         eine Q4_K_M-, Q5_K_M-, Q6_K- oder Q8_0-Datei nehmen"
                    )),
                    None => Err(format!("Tensor {name} fehlt in der Datei")),
                },
            }
        };
        let opt = |name: &str| -> Result<Option<TensorRef>, String> {
            if file.tensors.contains_key(name) || file.unsupported.iter().any(|(n, _)| n == name) {
                t(name).map(Some)
            } else {
                Ok(None)
            }
        };
        let vecf = |tr: &TensorRef| -> Vec<f32> {
            let mut v = vec![0f32; tr.elements()];
            dequantize_row(tr.ty, file.data(tr), &mut v);
            v
        };

        // Jede Form wird gegen die Metadaten geprüft: Eine Datei, deren Tensoren
        // nicht zu ihren Angaben passen, soll beim Laden scheitern und nicht
        // später mitten in der Rechnung.
        let used = std::cell::RefCell::new(std::collections::HashSet::<String>::new());
        let mat = |name: &str, rows: usize, cols: usize| -> Result<TensorRef, String> {
            let tr = t(name)?;
            check_matrix(&tr, rows, cols)?;
            used.borrow_mut().insert(name.to_string());
            Ok(tr)
        };
        let opt_mat = |name: &str, rows: usize, cols: usize| -> Result<Option<TensorRef>, String> {
            if opt(name)?.is_some() { mat(name, rows, cols).map(Some) } else { Ok(None) }
        };
        let vector = |name: &str, len: usize| -> Result<Vec<f32>, String> {
            let tr = t(name)?;
            if tr.elements() != len {
                return Err(format!("Tensor {name} hat {} Werte, erwartet sind {len}", tr.elements()));
            }
            used.borrow_mut().insert(name.to_string());
            let v = vecf(&tr);
            if v.iter().any(|x| !x.is_finite()) {
                return Err(format!("Tensor {name} enthält ungültige Werte (NaN oder unendlich)"));
            }
            Ok(v)
        };
        let opt_vector = |name: &str, len: usize| -> Result<Option<Vec<f32>>, String> {
            if opt(name)?.is_some() { vector(name, len).map(Some) } else { Ok(None) }
        };

        let d = cfg.n_embd;
        let (hk, hv) = (cfg.head_dim_k, cfg.head_dim_v);
        let tok_embd = t("token_embd.weight")?;
        cfg.n_vocab = *tok_embd.dims.get(1).ok_or("token_embd.weight hat keine zweite Dimension")?;
        check_matrix(&tok_embd, cfg.n_vocab, d)?;
        if cfg.n_vocab == 0 {
            return Err("token_embd.weight ist leer".into());
        }
        let output = opt_mat("output.weight", cfg.n_vocab, d)?.unwrap_or_else(|| tok_embd.clone());
        let output_norm = vector("output_norm.weight", d)?;
        let rope_factors = match opt("rope_freqs.weight")? {
            Some(tr) if tr.elements() >= cfg.rope_dims / 2 => {
                let v = vecf(&tr);
                if v.iter().any(|x| !x.is_finite() || *x == 0.0) {
                    return Err("rope_freqs.weight enthält ungültige Werte".into());
                }
                Some(v)
            }
            Some(tr) => return Err(format!("rope_freqs.weight hat {} Werte, nötig sind {}", tr.elements(), cfg.rope_dims / 2)),
            None => None,
        };
        if file.tensors.contains_key("rope_factors_long.weight") {
            return Err("Modelle mit LongRoPE (z. B. Phi-3 128k) kann die eigene Engine noch nicht rechnen".into());
        }

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let nkv = cfg.n_head_kv[i];
            let (qd, kd, vd, ff) = (cfg.n_head * hk, nkv * hk, nkv * hv, cfg.n_ff[i]);
            let wqkv = opt_mat(&p("attn_qkv.weight"), qd + kd + vd, d)?;
            let (wq, wk, wv) = if wqkv.is_some() {
                (None, None, None)
            } else {
                (
                    Some(mat(&p("attn_q.weight"), qd, d)?),
                    Some(mat(&p("attn_k.weight"), kd, d)?),
                    Some(mat(&p("attn_v.weight"), vd, d)?),
                )
            };
            let gate = opt_mat(&p("ffn_gate.weight"), ff, d)?;
            // Ohne eigenes Gate stecken Gate und Up in einer Matrix (Phi-3).
            let up = mat(&p("ffn_up.weight"), if gate.is_some() { ff } else { 2 * ff }, d)?;
            layers.push(Layer {
                attn_norm: vector(&p("attn_norm.weight"), d)?,
                wq,
                wk,
                wv,
                wqkv,
                bq: opt_vector(&p("attn_q.bias"), qd)?,
                bk: opt_vector(&p("attn_k.bias"), kd)?,
                bv: opt_vector(&p("attn_v.bias"), vd)?,
                q_norm: opt_vector(&p("attn_q_norm.weight"), hk)?,
                k_norm: opt_vector(&p("attn_k_norm.weight"), hk)?,
                wo: mat(&p("attn_output.weight"), d, cfg.n_head * hv)?,
                post_attn_norm: opt_vector(&p("post_attention_norm.weight"), d)?,
                ffn_norm: vector(&p("ffn_norm.weight"), d)?,
                gate,
                up,
                down: mat(&p("ffn_down.weight"), d, ff)?,
                post_ffn_norm: opt_vector(&p("post_ffw_norm.weight"), d)?,
            });
        }
        if file.tensors.keys().any(|k| k.contains("_exps")) {
            return Err("Mixture-of-Experts-Modelle kann die eigene Engine noch nicht rechnen".into());
        }
        // Ein Bias, den die Rechnung nicht kennt, würde stillschweigend fehlen
        // und die Ergebnisse verfälschen: lieber ablehnen.
        let used = used.into_inner();
        let mut stray: Vec<&String> =
            file.tensors.keys().filter(|k| k.ends_with(".bias") && !used.contains(*k)).collect();
        stray.sort();
        if let Some(name) = stray.first() {
            return Err(format!("Tensor {name} wird von der eigenen Engine noch nicht berücksichtigt"));
        }
        Ok(Model { file, cfg, tok_embd, output, output_norm, rope_factors, layers })
    }

    fn mat(&self, t: &TensorRef) -> QMatrix<'_> {
        QMatrix { ty: t.ty, data: self.file.data(t), rows: t.dims[1], cols: t.dims[0] }
    }

    pub fn new_cache(&self, capacity: usize) -> KvCache {
        let n = self.cfg.n_layer;
        KvCache { k: vec![Vec::new(); n], v: vec![Vec::new(); n], len: 0, capacity }
    }

    /// Typ der Gewichte, die den größten Teil der Datei ausmachen.
    pub fn main_type(&self) -> GgmlType {
        let mut by: std::collections::HashMap<&'static str, (u64, GgmlType)> = Default::default();
        for t in self.file.tensors.values() {
            let e = by.entry(t.ty.name()).or_insert((0, t.ty));
            e.0 += t.elements() as u64;
        }
        by.into_values().max_by_key(|(n, _)| *n).map(|(_, t)| t).unwrap_or(GgmlType::F32)
    }

    /// Rechnet `tokens` ab Position `cache.len` und gibt die Logits des
    /// letzten Tokens zurück (mit `all`: die aller Tokens hintereinander).
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache, all: bool) -> Result<Vec<f32>, String> {
        self.check_input(tokens, cache)?;
        if tokens.is_empty() {
            return Err("keine Tokens zu rechnen".into());
        }
        crate::pool().install(|| {
            let mut out = Vec::new();
            let chunks: Vec<&[u32]> = tokens.chunks(BATCH).collect();
            for (ci, chunk) in chunks.iter().enumerate() {
                let last = ci + 1 == chunks.len();
                let want = if all {
                    Want::AllLogits
                } else if last {
                    Want::LastLogits
                } else {
                    Want::Nothing
                };
                if let Some(l) = self.forward_batch(chunk, cache, want)? {
                    if all {
                        out.extend(l);
                    } else if last {
                        out = l;
                    }
                }
            }
            Ok(out)
        })
    }

    /// Rechnet `tokens` in den Cache, ohne Logits zu bilden (Prompt-Stücke vor dem letzten).
    pub fn feed(&self, tokens: &[u32], cache: &mut KvCache) -> Result<(), String> {
        self.check_input(tokens, cache)?;
        crate::pool().install(|| {
            for chunk in tokens.chunks(BATCH) {
                self.forward_batch(chunk, cache, Want::Nothing)?;
            }
            Ok(())
        })
    }

    /// Rechnet `tokens` ab Position `cache.len` und gibt die verborgenen
    /// Zustände aller Tokens nach der letzten Normierung zurück
    /// (`tokens.len() × n_embd`, zeilenweise). Daraus entstehen Embeddings.
    pub fn hidden(&self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<f32>, String> {
        self.check_input(tokens, cache)?;
        if tokens.is_empty() {
            return Err("keine Tokens zu rechnen".into());
        }
        crate::pool().install(|| {
            let mut out = Vec::with_capacity(tokens.len() * self.cfg.n_embd);
            for chunk in tokens.chunks(BATCH) {
                out.extend(self.forward_batch(chunk, cache, Want::Hidden)?.unwrap_or_default());
            }
            Ok(out)
        })
    }

    fn check_input(&self, tokens: &[u32], cache: &KvCache) -> Result<(), String> {
        if cache.len + tokens.len() > cache.capacity {
            return Err(format!("Kontext voll: {} + {} Tokens > {}", cache.len, tokens.len(), cache.capacity));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= self.cfg.n_vocab) {
            return Err(format!("Token {bad} liegt außerhalb des Vokabulars"));
        }
        Ok(())
    }

    fn forward_batch(&self, tokens: &[u32], cache: &mut KvCache, want: Want) -> Result<Option<Vec<f32>>, String> {
        let c = &self.cfg;
        let n = tokens.len();
        let d = c.n_embd;
        let p0 = cache.len;

        // Einbettung
        let emb = self.mat(&self.tok_embd);
        let mut x = vec![0f32; n * d];
        for (i, &tok) in tokens.iter().enumerate() {
            emb.dequantize_row(tok as usize, &mut x[i * d..(i + 1) * d]);
            if let Some(s) = c.embed_scale {
                x[i * d..(i + 1) * d].iter_mut().for_each(|v| *v *= s);
            }
        }

        let mut h = vec![0f32; n * d];
        for (il, layer) in self.layers.iter().enumerate() {
            let nkv = c.n_head_kv[il];
            let (hk, hv) = (c.head_dim_k, c.head_dim_v);
            let (qd, kd, vd) = (c.n_head * hk, nkv * hk, nkv * hv);

            rms_norm_rows(&x, &layer.attn_norm, c.eps, &mut h);
            let acts = Acts::new(&h, n, true);
            let (mut q, mut k, mut v) = (vec![0f32; n * qd], vec![0f32; n * kd], vec![0f32; n * vd]);
            if let Some(wqkv) = &layer.wqkv {
                let tot = qd + kd + vd;
                let mut qkv = vec![0f32; n * tot];
                matmul(&self.mat(wqkv), &acts, &mut qkv);
                for t in 0..n {
                    let r = &qkv[t * tot..(t + 1) * tot];
                    q[t * qd..(t + 1) * qd].copy_from_slice(&r[..qd]);
                    k[t * kd..(t + 1) * kd].copy_from_slice(&r[qd..qd + kd]);
                    v[t * vd..(t + 1) * vd].copy_from_slice(&r[qd + kd..]);
                }
            } else {
                matmul(&self.mat(layer.wq.as_ref().unwrap()), &acts, &mut q);
                matmul(&self.mat(layer.wk.as_ref().unwrap()), &acts, &mut k);
                matmul(&self.mat(layer.wv.as_ref().unwrap()), &acts, &mut v);
            }
            for (buf, bias, w) in [(&mut q, &layer.bq, qd), (&mut k, &layer.bk, kd), (&mut v, &layer.bv, vd)] {
                if let Some(b) = bias {
                    for row in buf.chunks_exact_mut(w) {
                        row.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                    }
                }
            }

            let swa = c.swa_layers[il];
            let rope = Rope {
                dims: c.rope_dims,
                base: if swa { c.rope_base_swa } else { c.rope_base },
                freq_scale: if swa { c.rope_freq_scale_swa } else { c.rope_freq_scale },
                neox: c.rope_neox,
                factors: self.rope_factors.as_deref(),
            };
            for t in 0..n {
                let pos = p0 + t;
                for head in q[t * qd..(t + 1) * qd].chunks_exact_mut(hk) {
                    if let Some(w) = &layer.q_norm {
                        rms_norm(head, w, c.eps);
                    }
                    rope.apply(head, pos);
                    head.iter_mut().for_each(|v| *v *= c.attn_scale);
                }
                for head in k[t * kd..(t + 1) * kd].chunks_exact_mut(hk) {
                    if let Some(w) = &layer.k_norm {
                        rms_norm(head, w, c.eps);
                    }
                    rope.apply(head, pos);
                }
            }
            cache.k[il].extend_from_slice(&k);
            cache.v[il].extend_from_slice(&v);

            // Aufmerksamkeit: jedes (Token, Kopf)-Paar für sich.
            let group = c.n_head / nkv;
            let kc = &cache.k[il];
            let vc = &cache.v[il];
            let window = if swa { c.swa_window } else { None };
            let softcap = c.attn_softcap;
            let mut att = vec![0f32; n * c.n_head * hv];
            att.par_chunks_mut(hv).enumerate().for_each(|(idx, out)| {
                let (t, head) = (idx / c.n_head, idx % c.n_head);
                let kvh = head / group;
                let pos = p0 + t;
                let from = match window {
                    Some(w) => (pos + 1).saturating_sub(w),
                    None => 0,
                };
                let qv = &q[t * qd + head * hk..t * qd + (head + 1) * hk];
                let mut scores: Vec<f32> = (from..=pos)
                    .map(|j| {
                        let kr = &kc[j * kd + kvh * hk..j * kd + (kvh + 1) * hk];
                        let s = crate::quant::dot_f32(qv, kr);
                        match softcap {
                            Some(cap) => cap * (s / cap).tanh(),
                            None => s,
                        }
                    })
                    .collect();
                softmax(&mut scores);
                out.fill(0.0);
                for (jj, &w) in scores.iter().enumerate() {
                    let j = from + jj;
                    let vr = &vc[j * vd + kvh * hv..j * vd + (kvh + 1) * hv];
                    for (o, &vv) in out.iter_mut().zip(vr) {
                        *o += w * vv;
                    }
                }
            });

            let mut o = vec![0f32; n * d];
            matmul(&self.mat(&layer.wo), &Acts::new(&att, n, true), &mut o);
            if let Some(w) = &layer.post_attn_norm {
                for row in o.chunks_exact_mut(d) {
                    rms_norm(row, w, c.eps);
                }
            }
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);

            // Feed-Forward
            rms_norm_rows(&x, &layer.ffn_norm, c.eps, &mut h);
            let acts = Acts::new(&h, n, true);
            let ff = c.n_ff[il];
            let mut a = vec![0f32; n * ff];
            match &layer.gate {
                Some(g) => {
                    let mut up = vec![0f32; n * ff];
                    matmul(&self.mat(g), &acts, &mut a);
                    matmul(&self.mat(&layer.up), &acts, &mut up);
                    for (g, u) in a.iter_mut().zip(&up) {
                        *g = act(c.act, *g) * u;
                    }
                }
                None => {
                    // Phi-3: Gate und Up in einer Matrix (erst Gate, dann Up).
                    let mut gu = vec![0f32; n * 2 * ff];
                    matmul(&self.mat(&layer.up), &acts, &mut gu);
                    for t in 0..n {
                        let r = &gu[t * 2 * ff..(t + 1) * 2 * ff];
                        for i in 0..ff {
                            a[t * ff + i] = act(c.act, r[i]) * r[ff + i];
                        }
                    }
                }
            }
            let mut f = vec![0f32; n * d];
            matmul(&self.mat(&layer.down), &Acts::new(&a, n, true), &mut f);
            if let Some(w) = &layer.post_ffn_norm {
                for row in f.chunks_exact_mut(d) {
                    rms_norm(row, w, c.eps);
                }
            }
            x.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
        }
        cache.len += n;

        let rows: Vec<usize> = match want {
            Want::Nothing => return Ok(None),
            Want::LastLogits => vec![n - 1],
            Want::AllLogits | Want::Hidden => (0..n).collect(),
        };
        let mut xs = Vec::with_capacity(rows.len() * d);
        for &r in &rows {
            let mut row = x[r * d..(r + 1) * d].to_vec();
            rms_norm(&mut row, &self.output_norm, c.eps);
            xs.extend(row);
        }
        if want == Want::Hidden {
            return Ok(Some(xs));
        }
        let mut logits = vec![0f32; rows.len() * c.n_vocab];
        matmul(&self.mat(&self.output), &Acts::new(&xs, rows.len(), true), &mut logits);
        if let Some(cap) = c.final_softcap {
            logits.iter_mut().for_each(|l| *l = cap * (*l / cap).tanh());
        }
        Ok(Some(logits))
    }
}

/// Prüft eine Gewichtsmatrix: Form wie erwartet und Zeilen aus ganzen Blöcken.
fn check_matrix(t: &TensorRef, rows: usize, cols: usize) -> Result<(), String> {
    if t.dims.len() != 2 || t.dims[0] != cols || t.dims[1] != rows {
        return Err(format!(
            "Tensor {} hat die Form {:?}, erwartet ist [{cols}, {rows}] (Metadaten und Gewichte passen nicht zusammen)",
            t.name, t.dims
        ));
    }
    if !cols.is_multiple_of(t.ty.block_len()) {
        return Err(format!("Tensor {}: Zeilenlänge {cols} passt nicht in {}-Blöcke", t.name, t.ty.name()));
    }
    Ok(())
}

#[inline]
fn act(a: Act, x: f32) -> f32 {
    match a {
        Act::Silu => silu(x),
        Act::Gelu => gelu(x),
    }
}
