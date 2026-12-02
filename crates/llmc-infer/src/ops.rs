//! Rechenoperationen: Matrixprodukt (parallel, mit AVX2 wo vorhanden),
//! Normierung, Rotation (RoPE), Aktivierungen.

// Eines der Module, in denen `unsafe` erlaubt ist (siehe AGENTS.md).
#![allow(unsafe_code)]

use crate::quant::{Acts, GgmlType, Kernel, decode_row, dequantize_row, dot_f32, dot_scaled, kernel};
use rayon::prelude::*;
use std::cell::RefCell;

/// Eine Gewichtsmatrix im Dateiformat: `rows` Zeilen zu je `cols` Werten.
#[derive(Clone, Copy)]
pub struct QMatrix<'a> {
    pub ty: GgmlType,
    pub data: &'a [u8],
    pub rows: usize,
    pub cols: usize,
}

impl QMatrix<'_> {
    pub fn row(&self, r: usize) -> &[u8] {
        let rb = self.ty.row_bytes(self.cols);
        &self.data[r * rb..(r + 1) * rb]
    }

    pub fn dequantize_row(&self, r: usize, out: &mut [f32]) {
        dequantize_row(self.ty, self.row(r), out);
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
// SAFETY: Der Zeiger zeigt in den Ausgabepuffer von `matmul`, der länger lebt als
// alle Rechen-Threads; jeder Thread schreibt nur die Zeilen seines eigenen Stücks.
unsafe impl Send for SendPtr {}
// SAFETY: wie oben; kein Thread liest, was ein anderer schreibt.
unsafe impl Sync for SendPtr {}

/// Arbeitsspeicher eines Rechen-Threads für eine dekodierte Zeile.
#[derive(Default)]
struct Scratch {
    q: Vec<i8>,
    sc: Vec<f32>,
    mn: Vec<f32>,
    f: Vec<f32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// `out[t][r] = Σ_c W[r][c] · x[t][c]` für alle Tokens `t`.
pub fn matmul(w: &QMatrix, x: &Acts, out: &mut [f32]) {
    assert_eq!(x.dim, w.cols, "Matrixbreite passt nicht");
    assert_eq!(out.len(), x.n_tokens * w.rows);
    let threads = rayon::current_num_threads().max(1);
    // Genug Stücke für gute Lastverteilung, aber nicht zu kleine.
    let chunk = (w.rows / (threads * 4)).clamp(1, 64);
    let ptr = SendPtr(out.as_mut_ptr());
    let n_chunks = w.rows.div_ceil(chunk);
    // Immer im Pool der Engine (kostet nichts, wenn der Aufrufer schon darin läuft).
    crate::in_pool(|| {
        (0..n_chunks).into_par_iter().for_each(|c| {
            let r0 = c * chunk;
            let r1 = (r0 + chunk).min(w.rows);
            SCRATCH.with(|s| rows_dispatch(w, x, r0, r1, ptr, &mut s.borrow_mut()));
        });
    });
}

fn rows_dispatch(w: &QMatrix, x: &Acts, r0: usize, r1: usize, out: SendPtr, s: &mut Scratch) {
    match kernel() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `kernel()` meldet AVX2 nur, wenn die CPU AVX2 und FMA kann.
        Kernel::Avx2 => unsafe { rows_avx2(w, x, r0, r1, out, s) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `kernel()` meldet NEON nur, wenn die CPU es kann.
        Kernel::Neon => unsafe { rows_neon(w, x, r0, r1, out, s) },
        _ => rows_body(w, x, r0, r1, out, s),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows_avx2(w: &QMatrix, x: &Acts, r0: usize, r1: usize, out: SendPtr, s: &mut Scratch) {
    rows_body(w, x, r0, r1, out, s);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn rows_neon(w: &QMatrix, x: &Acts, r0: usize, r1: usize, out: SendPtr, s: &mut Scratch) {
    rows_body(w, x, r0, r1, out, s);
}

// Keine Closures hier drin: die erbten die Zielmerkmale (AVX2) nicht.
#[inline(always)]
fn rows_body(w: &QMatrix, x: &Acts, r0: usize, r1: usize, out: SendPtr, s: &mut Scratch) {
    let cols = w.cols;
    let float = w.ty.is_float();
    if float {
        s.f.resize(cols, 0.0);
    } else {
        s.q.resize(cols, 0);
        s.sc.resize(cols / 16, 0.0);
        s.mn.resize(cols / 16, 0.0);
    }
    for r in r0..r1 {
        let row = w.row(r);
        if float {
            let aligned = if w.ty == GgmlType::F32 {
                // SAFETY: f32 hat keine ungültigen Bitmuster.
                match unsafe { row.align_to::<f32>() } {
                    (&[], mid, &[]) => Some(mid),
                    _ => None,
                }
            } else {
                None
            };
            let wf: &[f32] = match aligned {
                Some(m) => m,
                None => {
                    dequantize_row(w.ty, row, &mut s.f);
                    &s.f
                }
            };
            for t in 0..x.n_tokens {
                let v = dot_f32(wf, x.token_f(t));
                // SAFETY: Jede Zeile `r` gehört genau einem Stück.
                unsafe { *out.0.add(t * w.rows + r) = v };
            }
        } else {
            decode_row(w.ty, row, &mut s.q, &mut s.sc, &mut s.mn);
            let has_min = w.ty.has_min();
            for t in 0..x.n_tokens {
                let o = t * cols;
                let mut v = dot_scaled(&s.q, &s.sc, &x.q[o..o + cols], &x.d[o / 32..(o + cols) / 32]);
                if has_min {
                    v -= dot_f32(&s.mn, &x.ds16[o / 16..(o + cols) / 16]);
                }
                // SAFETY: Jede Zeile `r` gehört genau einem Stück.
                unsafe { *out.0.add(t * w.rows + r) = v };
            }
        }
    }
}

pub fn rms_norm(x: &mut [f32], w: &[f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    for (v, g) in x.iter_mut().zip(w) {
        *v *= s * g;
    }
}

/// RMS-Norm für mehrere Tokens auf einmal, Ergebnis in `out`.
pub fn rms_norm_rows(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    out.copy_from_slice(x);
    for row in out.chunks_exact_mut(w.len()) {
        rms_norm(row, w, eps);
    }
}

/// Parameter der Rotationseinbettung für eine Schicht.
#[derive(Clone, Copy)]
pub struct Rope<'a> {
    pub dims: usize,
    pub base: f32,
    /// 1 / Skalierungsfaktor (lineare Skalierung).
    pub freq_scale: f32,
    /// NEOX: Paare (i, i + d/2); sonst benachbarte Paare (2i, 2i+1).
    pub neox: bool,
    pub factors: Option<&'a [f32]>,
}

impl Rope<'_> {
    /// Dreht einen Kopf `v` (Länge `head_dim`) für Position `pos`.
    pub fn apply(&self, v: &mut [f32], pos: usize) {
        let half = self.dims / 2;
        for i in 0..half {
            let mut theta = pos as f32 * self.freq_scale * self.base.powf(-2.0 * i as f32 / self.dims as f32);
            if let Some(f) = self.factors {
                theta /= f[i];
            }
            let (s, c) = theta.sin_cos();
            let (a, b) = if self.neox { (i, i + half) } else { (2 * i, 2 * i + 1) };
            let (x0, x1) = (v[a], v[b]);
            v[a] = x0 * c - x1 * s;
            v[b] = x0 * s + x1 * c;
        }
    }
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// GELU in der tanh-Näherung (wie ggml_gelu).
#[inline]
pub fn gelu(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2/π)
    0.5 * x * (1.0 + (C * x * (1.0 + 0.044715 * x * x)).tanh())
}
