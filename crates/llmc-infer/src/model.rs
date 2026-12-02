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
        let rope_base_swa = g.f64(&k("rope.freq_base_swa")).unwrap_or(10_000.0) as f32;
        let scaling = g.str(&k("rope.scaling.type")).unwrap_or("none");
        let factor = g.f64(&k("rope.scaling.factor")).or_else(|| g.f64(&k("rope.scale_linear"))).unwrap_or(1.0);
        let rope_freq_scale = match scaling {
            "linear" | "none" if factor > 0.0 => 1.0 / factor as f32,
            "yarn" | "longrope" => return Err(format!("RoPE-Skalierung {scaling:?} wird noch nicht unterstützt")),
            _ => 1.0,
        };
        let ctx_train = g.u64(&k("context_length")).unwrap_or(4096) as usize;
        let gemma = arch.starts_with("gemma");
        let rope_neox = arch != "llama" && arch != "mistral";

        // Gemma 2/3: 27B skaliert mit der Einbettungsbreite statt der Kopfbreite.
        let big_gemma = (arch == "gemma2" && n_layer == 46) || (arch == "gemma3" && n_layer == 62);
        let attn_scale = if big_gemma {
            1.0 / ((n_embd / n_head) as f32).sqrt()
        } else {
            1.0 / (head_dim_k as f32).sqrt()
        };

        let swa_window = g.u64(&k("attention.sliding_window")).map(|v| v as usize).filter(|&w| w > 0);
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
            rope_neox,
            ctx_train,
            embed_scale: gemma.then(|| (n_embd as f32).sqrt()),
            act: if gemma { Act::Gelu } else { Act::Silu },
            attn_scale,
            attn_softcap: g.f64(&k("attn_logit_softcapping")).map(|v| v as f32).filter(|&v| v > 0.0 && arch == "gemma2"),
            final_softcap: g.f64(&k("final_logit_softcapping")).map(|v| v as f32).filter(|&v| v > 0.0),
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
        let norm = |name: &str| -> Result<Vec<f32>, String> { Ok(vecf(&t(name)?)) };
        let opt_vec = |name: &str| -> Result<Option<Vec<f32>>, String> { Ok(opt(name)?.map(|tr| vecf(&tr))) };

        let tok_embd = t("token_embd.weight")?;
        cfg.n_vocab = *tok_embd.dims.get(1).ok_or("token_embd.weight hat keine zweite Dimension")?;
        let output = opt("output.weight")?.unwrap_or_else(|| tok_embd.clone());
        let output_norm = norm("output_norm.weight")?;
        let rope_factors = opt_vec("rope_freqs.weight")?;
        if file.tensors.contains_key("rope_factors_long.weight") {
            return Err("Modelle mit LongRoPE (z. B. Phi-3 128k) kann die eigene Engine noch nicht rechnen".into());
        }

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let wqkv = opt(&p("attn_qkv.weight"))?;
            let (wq, wk, wv) = if wqkv.is_some() {
                (None, None, None)
            } else {
                (Some(t(&p("attn_q.weight"))?), Some(t(&p("attn_k.weight"))?), Some(t(&p("attn_v.weight"))?))
            };
            let post_attn_norm = opt_vec(&p("post_attention_norm.weight"))?;
            layers.push(Layer {
                attn_norm: norm(&p("attn_norm.weight"))?,
                wq,
                wk,
                wv,
                wqkv,
                bq: opt_vec(&p("attn_q.bias"))?,
                bk: opt_vec(&p("attn_k.bias"))?,
                bv: opt_vec(&p("attn_v.bias"))?,
                q_norm: opt_vec(&p("attn_q_norm.weight"))?,
                k_norm: opt_vec(&p("attn_k_norm.weight"))?,
                wo: t(&p("attn_output.weight"))?,
                post_attn_norm,
                ffn_norm: norm(&p("ffn_norm.weight"))?,
                gate: opt(&p("ffn_gate.weight"))?,
                up: t(&p("ffn_up.weight"))?,
                down: t(&p("ffn_down.weight"))?,
                post_ffn_norm: opt_vec(&p("post_ffw_norm.weight"))?,
            });
        }
        if file.tensors.keys().any(|k| k.contains("_exps")) {
            return Err("Mixture-of-Experts-Modelle kann die eigene Engine noch nicht rechnen".into());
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
        if cache.len + tokens.len() > cache.capacity {
            return Err(format!("Kontext voll: {} + {} Tokens > {}", cache.len, tokens.len(), cache.capacity));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= self.cfg.n_vocab) {
            return Err(format!("Token {bad} liegt außerhalb des Vokabulars"));
        }
        let mut out = Vec::new();
        let chunks: Vec<&[u32]> = tokens.chunks(BATCH).collect();
        for (ci, chunk) in chunks.iter().enumerate() {
            let last = ci + 1 == chunks.len();
            let want = if all { Some(true) } else if last { Some(false) } else { None };
            if let Some(l) = self.forward_batch(chunk, cache, want)? {
                if all {
                    out.extend(l);
                } else if last {
                    out = l;
                }
            }
        }
        Ok(out)
    }

    /// `want`: `None` keine Logits, `Some(false)` nur das letzte Token, `Some(true)` alle.
    fn forward_batch(&self, tokens: &[u32], cache: &mut KvCache, want: Option<bool>) -> Result<Option<Vec<f32>>, String> {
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
                freq_scale: if swa { 1.0 } else { c.rope_freq_scale },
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

        let Some(all_rows) = want else { return Ok(None) };
        let rows: Vec<usize> = if all_rows { (0..n).collect() } else { vec![n - 1] };
        let mut xs = Vec::with_capacity(rows.len() * d);
        for &r in &rows {
            let mut row = x[r * d..(r + 1) * d].to_vec();
            rms_norm(&mut row, &self.output_norm, c.eps);
            xs.extend(row);
        }
        let mut logits = vec![0f32; rows.len() * c.n_vocab];
        matmul(&self.mat(&self.output), &Acts::new(&xs, rows.len(), true), &mut logits);
        if let Some(cap) = c.final_softcap {
            logits.iter_mut().for_each(|l| *l = cap * (*l / cap).tanh());
        }
        Ok(Some(logits))
    }
}

#[inline]
fn act(a: Act, x: f32) -> f32 {
    match a {
        Act::Silu => silu(x),
        Act::Gelu => gelu(x),
    }
}
