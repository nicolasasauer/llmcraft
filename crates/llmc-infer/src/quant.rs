//! Tensortypen von GGUF und wie man sie liest.
//!
//! Alle quantisierten Typen werden zeilenweise in eine gemeinsame Form
//! gebracht: ganzzahlige Werte `q` (passen in i8) und je 16 Werte eine Skala
//! `sc` und ein Minimum `mn`, sodass `w = sc · q − mn`. Damit reicht ein
//! einziger Rechenkern für alle Formate, und der lässt sich gut vektorisieren.
//! Die Aktivierungen werden dafür in Blöcken zu 32 Werten auf int8 gebracht
//! (wie `Q8_0` in llama.cpp).

// Eines der Module, in denen `unsafe` erlaubt ist (siehe AGENTS.md).
#![allow(unsafe_code)]

use crate::f16::{bf16_to_f32, f16_to_f32};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
}

pub const QK_K: usize = 256;

impl GgmlType {
    pub fn from_id(id: u32) -> Result<Self, String> {
        Ok(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            30 => Self::BF16,
            other => return Err(format!("Tensortyp {} wird von der eigenen Engine noch nicht unterstützt", type_name(other))),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
        }
    }

    /// Werte pro Block.
    pub fn block_len(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 => 32,
            _ => QK_K,
        }
    }

    /// Bytes pro Block.
    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q2_K => 84,
            Self::Q3_K => 110,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
        }
    }

    /// Hat der Typ Minima (`w = sc · q − mn` mit `mn ≠ 0`)?
    pub fn has_min(self) -> bool {
        matches!(self, Self::Q4_1 | Self::Q5_1 | Self::Q2_K | Self::Q4_K | Self::Q5_K)
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }

    pub fn row_bytes(self, n: usize) -> usize {
        n / self.block_len() * self.block_bytes()
    }
}

/// Name eines ggml-Typs, auch für Typen, die die Engine nicht kann.
pub fn type_name(id: u32) -> String {
    let n = match id {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        _ => return format!("#{id}"),
    };
    n.to_string()
}

#[inline(always)]
fn rd_f16(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// 6-Bit-Skala und -Minimum eines Unterblocks von Q4_K/Q5_K.
#[inline(always)]
fn scale_min_k4(j: usize, s: &[u8]) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        ((s[j + 4] & 0x0f) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4))
    }
}

/// Bringt eine quantisierte Zeile in die gemeinsame Form. `q` hat so viele
/// Einträge wie die Zeile Werte, `sc` und `mn` je einen pro 16 Werte.
#[inline(always)]
pub fn decode_row(ty: GgmlType, row: &[u8], q: &mut [i8], sc: &mut [f32], mn: &mut [f32]) {
    match ty {
        GgmlType::Q4_0 => blocks::<18, 32>(row, q, sc, mn, dec_q4_0),
        GgmlType::Q4_1 => blocks::<20, 32>(row, q, sc, mn, dec_q4_1),
        GgmlType::Q5_0 => blocks::<22, 32>(row, q, sc, mn, dec_q5_0),
        GgmlType::Q5_1 => blocks::<24, 32>(row, q, sc, mn, dec_q5_1),
        GgmlType::Q8_0 => blocks::<34, 32>(row, q, sc, mn, dec_q8_0),
        GgmlType::Q2_K => blocks::<84, 256>(row, q, sc, mn, dec_q2_k),
        GgmlType::Q3_K => blocks::<110, 256>(row, q, sc, mn, dec_q3_k),
        GgmlType::Q4_K => blocks::<144, 256>(row, q, sc, mn, dec_q4_k),
        GgmlType::Q5_K => blocks::<176, 256>(row, q, sc, mn, dec_q5_k),
        GgmlType::Q6_K => blocks::<210, 256>(row, q, sc, mn, dec_q6_k),
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => unreachable!("Gleitkommazeilen werden nicht dekodiert"),
    }
}

/// Entpackt einen Block fester Größe.
type BlockFn<const BB: usize, const BL: usize> = fn(&[u8; BB], &mut [i8; BL], &mut [f32], &mut [f32]);

/// Läuft über die Blöcke einer Zeile. Feste Größen, damit der Compiler
/// keine Grenzprüfungen braucht und vektorisieren kann.
#[inline(always)]
fn blocks<const BB: usize, const BL: usize>(
    row: &[u8],
    q: &mut [i8],
    sc: &mut [f32],
    mn: &mut [f32],
    f: BlockFn<BB, BL>,
) {
    let g = BL / 16;
    for (((blk, q), sc), mn) in
        row.chunks_exact(BB).zip(q.chunks_exact_mut(BL)).zip(sc.chunks_exact_mut(g)).zip(mn.chunks_exact_mut(g))
    {
        // chunks_exact liefert genau BB bzw. BL Werte; die Umwandlung gelingt immer.
        if let (Ok(blk), Ok(q)) = (blk.try_into(), q.try_into()) {
            f(blk, q, sc, mn);
        }
    }
}

#[inline(always)]
fn dec_q4_0(b: &[u8; 18], q: &mut [i8; 32], sc: &mut [f32], mn: &mut [f32]) {
    let d = rd_f16(b, 0);
    for j in 0..16 {
        let v = b[2 + j];
        q[j] = (v & 0x0f) as i8 - 8;
        q[j + 16] = (v >> 4) as i8 - 8;
    }
    sc.fill(d);
    mn.fill(0.0);
}

#[inline(always)]
fn dec_q4_1(b: &[u8; 20], q: &mut [i8; 32], sc: &mut [f32], mn: &mut [f32]) {
    let (d, m) = (rd_f16(b, 0), rd_f16(b, 2));
    for j in 0..16 {
        let v = b[4 + j];
        q[j] = (v & 0x0f) as i8;
        q[j + 16] = (v >> 4) as i8;
    }
    sc.fill(d);
    mn.fill(-m);
}

#[inline(always)]
fn dec_q5_0(b: &[u8; 22], q: &mut [i8; 32], sc: &mut [f32], mn: &mut [f32]) {
    let d = rd_f16(b, 0);
    let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
    for j in 0..16 {
        let v = b[6 + j];
        q[j] = ((v & 0x0f) | ((((qh >> j) & 1) as u8) << 4)) as i8 - 16;
        q[j + 16] = ((v >> 4) | ((((qh >> (j + 16)) & 1) as u8) << 4)) as i8 - 16;
    }
    sc.fill(d);
    mn.fill(0.0);
}

#[inline(always)]
fn dec_q5_1(b: &[u8; 24], q: &mut [i8; 32], sc: &mut [f32], mn: &mut [f32]) {
    let (d, m) = (rd_f16(b, 0), rd_f16(b, 2));
    let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    for j in 0..16 {
        let v = b[8 + j];
        q[j] = ((v & 0x0f) | ((((qh >> j) & 1) as u8) << 4)) as i8;
        q[j + 16] = ((v >> 4) | ((((qh >> (j + 16)) & 1) as u8) << 4)) as i8;
    }
    sc.fill(d);
    mn.fill(-m);
}

#[inline(always)]
fn dec_q8_0(b: &[u8; 34], q: &mut [i8; 32], sc: &mut [f32], mn: &mut [f32]) {
    let d = rd_f16(b, 0);
    for j in 0..32 {
        q[j] = b[2 + j] as i8;
    }
    sc.fill(d);
    mn.fill(0.0);
}

/// scales[16] · qs[64] · d · dmin
#[inline(always)]
fn dec_q2_k(b: &[u8; 84], q: &mut [i8; 256], sc: &mut [f32], mn: &mut [f32]) {
    let d = rd_f16(b, 80);
    let dmin = rd_f16(b, 82);
    for half in 0..2 {
        for j in 0..4 {
            for l in 0..32 {
                q[half * 128 + j * 32 + l] = ((b[16 + half * 32 + l] >> (2 * j)) & 3) as i8;
            }
        }
    }
    for g in 0..16 {
        sc[g] = d * (b[g] & 0x0f) as f32;
        mn[g] = dmin * (b[g] >> 4) as f32;
    }
}

/// hmask[32] · qs[64] · scales[12] · d
#[inline(always)]
fn dec_q3_k(b: &[u8; 110], q: &mut [i8; 256], sc: &mut [f32], mn: &mut [f32]) {
    let d = rd_f16(b, 108);
    for half in 0..2 {
        for j in 0..4 {
            let bit = 1u8 << (half * 4 + j);
            for l in 0..32 {
                let lo = ((b[32 + half * 32 + l] >> (2 * j)) & 3) as i8;
                q[half * 128 + j * 32 + l] = lo - if b[l] & bit != 0 { 0 } else { 4 };
            }
        }
    }
    let s = &b[96..108];
    let mut aux = [0u32; 4];
    for i in 0..3 {
        aux[i] = u32::from_le_bytes([s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]]);
    }
    const KM1: u32 = 0x0303_0303;
    const KM2: u32 = 0x0f0f_0f0f;
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KM2) | (((tmp >> 4) & KM1) << 4);
    aux[3] = ((aux[1] >> 4) & KM2) | (((tmp >> 6) & KM1) << 4);
    aux[0] = (aux[0] & KM2) | ((tmp & KM1) << 4);
    aux[1] = (aux[1] & KM2) | (((tmp >> 2) & KM1) << 4);
    for g in 0..16 {
        let v = (aux[g / 4] >> (8 * (g % 4))) as u8 as i8;
        sc[g] = d * (v as i32 - 32) as f32;
    }
    mn.fill(0.0);
}

/// d · dmin · scales[12] · qs[128]
#[inline(always)]
fn dec_q4_k(b: &[u8; 144], q: &mut [i8; 256], sc: &mut [f32], mn: &mut [f32]) {
    let d = rd_f16(b, 0);
    let dmin = rd_f16(b, 2);
    for j in 0..4 {
        for l in 0..32 {
            let v = b[16 + j * 32 + l];
            q[j * 64 + l] = (v & 0x0f) as i8;
            q[j * 64 + 32 + l] = (v >> 4) as i8;
        }
    }
    k4_scales(&b[4..16], d, dmin, sc, mn);
}

/// d · dmin · scales[12] · qh[32] · qs[128]
#[inline(always)]
fn dec_q5_k(b: &[u8; 176], q: &mut [i8; 256], sc: &mut [f32], mn: &mut [f32]) {
    let d = rd_f16(b, 0);
    let dmin = rd_f16(b, 2);
    for j in 0..4 {
        for l in 0..32 {
            let v = b[48 + j * 32 + l];
            let h = b[16 + l];
            q[j * 64 + l] = ((v & 0x0f) | (((h >> (2 * j)) & 1) << 4)) as i8;
            q[j * 64 + 32 + l] = ((v >> 4) | (((h >> (2 * j + 1)) & 1) << 4)) as i8;
        }
    }
    k4_scales(&b[4..16], d, dmin, sc, mn);
}

#[inline(always)]
fn k4_scales(s: &[u8], d: f32, dmin: f32, sc: &mut [f32], mn: &mut [f32]) {
    for sb in 0..8 {
        let (s6, m6) = scale_min_k4(sb, s);
        let (a, b) = (d * s6 as f32, dmin * m6 as f32);
        sc[2 * sb] = a;
        sc[2 * sb + 1] = a;
        mn[2 * sb] = b;
        mn[2 * sb + 1] = b;
    }
}

/// ql[128] · qh[64] · scales[16] (i8) · d
#[inline(always)]
fn dec_q6_k(b: &[u8; 210], q: &mut [i8; 256], sc: &mut [f32], mn: &mut [f32]) {
    let d = rd_f16(b, 208);
    for half in 0..2 {
        let (lo, hi, o) = (half * 64, 128 + half * 32, half * 128);
        for l in 0..32 {
            let h = b[hi + l];
            let (a, c) = (b[lo + l], b[lo + 32 + l]);
            q[o + l] = ((a & 0x0f) | ((h & 3) << 4)) as i8 - 32;
            q[o + 32 + l] = ((c & 0x0f) | (((h >> 2) & 3) << 4)) as i8 - 32;
            q[o + 64 + l] = ((a >> 4) | (((h >> 4) & 3) << 4)) as i8 - 32;
            q[o + 96 + l] = ((c >> 4) | (((h >> 6) & 3) << 4)) as i8 - 32;
        }
    }
    for g in 0..16 {
        sc[g] = d * (b[192 + g] as i8) as f32;
    }
    mn.fill(0.0);
}

/// Eine ganze Zeile (beliebiger Typ) in f32 auspacken.
pub fn dequantize_row(ty: GgmlType, row: &[u8], out: &mut [f32]) {
    let n = out.len();
    match ty {
        GgmlType::F32 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes([row[4 * i], row[4 * i + 1], row[4 * i + 2], row[4 * i + 3]]);
            }
        }
        GgmlType::F16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f16_to_f32(u16::from_le_bytes([row[2 * i], row[2 * i + 1]]));
            }
        }
        GgmlType::BF16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = bf16_to_f32(u16::from_le_bytes([row[2 * i], row[2 * i + 1]]));
            }
        }
        _ => {
            let mut q = vec![0i8; n];
            let mut sc = vec![0f32; n / 16];
            let mut mn = vec![0f32; n / 16];
            decode_row(ty, row, &mut q, &mut sc, &mut mn);
            for (i, o) in out.iter_mut().enumerate() {
                *o = sc[i / 16] * q[i] as f32 - mn[i / 16];
            }
        }
    }
}

/// Aktivierungen eines oder mehrerer Tokens, vorbereitet für die Rechenkerne:
/// als f32 (für Gleitkomma-Gewichte) und als int8 in Blöcken zu 32.
pub struct Acts {
    pub n_tokens: usize,
    pub dim: usize,
    pub f: Vec<f32>,
    pub q: Vec<i8>,
    /// Skala je 32 Werte.
    pub d: Vec<f32>,
    /// Summe der int8-Werte je 16 Werte (für die Minima).
    pub s16: Vec<i32>,
    /// `s16 · d` als f32: Summe der Aktivierungen je 16 Werte.
    pub ds16: Vec<f32>,
}

impl Acts {
    pub fn new(x: &[f32], n_tokens: usize, quantize: bool) -> Self {
        let dim = x.len() / n_tokens;
        let mut a = Acts { n_tokens, dim, f: x.to_vec(), q: Vec::new(), d: Vec::new(), s16: Vec::new(), ds16: Vec::new() };
        if quantize && dim.is_multiple_of(32) {
            a.q = vec![0; x.len()];
            a.d = vec![0.0; x.len() / 32];
            a.s16 = vec![0; x.len() / 16];
            for (b, chunk) in x.chunks_exact(32).enumerate() {
                let amax = chunk.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                a.d[b] = d;
                let q = &mut a.q[b * 32..b * 32 + 32];
                for (qi, &v) in q.iter_mut().zip(chunk) {
                    *qi = (v * id).round() as i8;
                }
                a.s16[2 * b] = q[..16].iter().map(|&v| v as i32).sum();
                a.s16[2 * b + 1] = q[16..].iter().map(|&v| v as i32).sum();
            }
            a.ds16 = a.s16.iter().enumerate().map(|(g, &v)| v as f32 * a.d[g / 2]).collect();
        }
        a
    }

    pub fn token_f(&self, t: usize) -> &[f32] {
        &self.f[t * self.dim..(t + 1) * self.dim]
    }
}

/// Skalarprodukt einer dekodierten Gewichtszeile mit den int8-Aktivierungen
/// eines Tokens, einschließlich Minima. Einfache Referenz für Tests; im
/// Betrieb rechnen [`dot_scaled`] und [`dot_f32`].
#[cfg(test)]
#[allow(clippy::needless_range_loop)]
fn dot_decoded(q: &[i8], sc: &[f32], mn: &[f32], aq: &[i8], ad: &[f32], as16: &[i32]) -> f32 {
    let ng = q.len() / 16;
    let mut acc = 0f32;
    let mut g = 0;
    // Je 16 Werte eine ganzzahlige Summe; der Compiler vektorisiert die innere Schleife.
    while g < ng {
        let n = (ng - g).min(16);
        let mut isum = [0i32; 16];
        for k in 0..n {
            let o = (g + k) * 16;
            let (wq, xq) = (&q[o..o + 16], &aq[o..o + 16]);
            let mut s = 0i32;
            for i in 0..16 {
                s += wq[i] as i32 * xq[i] as i32;
            }
            isum[k] = s;
        }
        for k in 0..n {
            let gg = g + k;
            let da = ad[gg / 2];
            acc += da * (sc[gg] * isum[k] as f32 - mn[gg] * as16[gg] as f32);
        }
        g += n;
    }
    acc
}

/// Welcher Rechenkern das Skalarprodukt der int8-Werte rechnet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// x86-64 mit AVX2 und FMA, von Hand vektorisiert.
    Avx2,
    /// ARM64 mit NEON, von Hand vektorisiert.
    Neon,
    /// Überall sonst: einfacher Code, den der Compiler vektorisiert.
    Portable,
}

impl Kernel {
    pub fn name(self) -> &'static str {
        match self {
            Kernel::Avx2 => "AVX2",
            Kernel::Neon => "NEON",
            Kernel::Portable => "portabel (ohne SIMD-Kern, langsamer)",
        }
    }
}

/// Der Kern für diesen Rechner. Ein SIMD-Kern wird nur genommen, wenn die CPU
/// ihn kann und er bei einem Selbsttest dasselbe liefert wie der einfache Code.
pub fn kernel() -> Kernel {
    use std::sync::OnceLock;
    static K: OnceLock<Kernel> = OnceLock::new();
    *K.get_or_init(|| {
        let wanted = if std::env::var_os("LLMCRAFT_NO_SIMD").is_some() { Kernel::Portable } else { detect_kernel() };
        if wanted != Kernel::Portable && !self_test(wanted) {
            return Kernel::Portable;
        }
        wanted
    })
}

fn detect_kernel() -> Kernel {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return Kernel::Avx2;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return Kernel::Neon;
    }
    Kernel::Portable
}

/// Vergleicht einen SIMD-Kern mit dem einfachen Code auf festen Werten, die
/// den ganzen Wertebereich abdecken.
fn self_test(k: Kernel) -> bool {
    let n = 256;
    let mut seed = 0x2545_f491u32;
    let mut rnd = |lo: i32, hi: i32| {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        lo + ((seed >> 16) as i32).rem_euclid(hi - lo + 1)
    };
    let mut q: Vec<i8> = (0..n).map(|_| rnd(-128, 127) as i8).collect();
    let mut aq: Vec<i8> = (0..n).map(|_| rnd(-127, 127) as i8).collect();
    // Die Ränder ausdrücklich: größte Beträge nebeneinander.
    q[..4].copy_from_slice(&[-128, -128, 127, 127]);
    aq[..4].copy_from_slice(&[-127, 127, -127, 127]);
    let sc: Vec<f32> = (0..n / 16).map(|_| rnd(1, 200) as f32 / 64.0).collect();
    let ad: Vec<f32> = (0..n / 32).map(|_| rnd(1, 200) as f32 / 128.0).collect();
    let want = dot_scaled_portable(&q, &sc, &aq, &ad);
    let got = dot_scaled_with(k, &q, &sc, &aq, &ad);
    (got - want).abs() <= 1e-4 * want.abs().max(1.0)
}

/// Wie [`dot_decoded`], aber ohne den Minimum-Term (den rechnet der Aufrufer
/// mit [`dot_f32`] über `mn` und `ds16`). `q` und `aq` sind gleich lang, ein
/// Vielfaches von 32; `sc` hat einen Wert je 16, `ad` einen je 32 Werte.
#[inline(always)]
pub fn dot_scaled(q: &[i8], sc: &[f32], aq: &[i8], ad: &[f32]) -> f32 {
    dot_scaled_with(kernel(), q, sc, aq, ad)
}

#[inline(always)]
fn dot_scaled_with(k: Kernel, q: &[i8], sc: &[f32], aq: &[i8], ad: &[f32]) -> f32 {
    // Die SIMD-Kerne lesen ohne Grenzprüfung: die Längen hier einmal sichern.
    let nb = q.len() / 32;
    assert!(aq.len() >= nb * 32 && sc.len() >= nb * 2 && ad.len() >= nb, "Längen passen nicht zusammen");
    match k {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `kernel()` hat AVX2 und FMA geprüft, die Längen stehen oben.
        Kernel::Avx2 => unsafe { dot_scaled_avx2(q, sc, aq, ad) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `kernel()` hat NEON geprüft, die Längen stehen oben.
        Kernel::Neon => unsafe { dot_scaled_neon(q, sc, aq, ad) },
        _ => dot_scaled_portable(q, sc, aq, ad),
    }
}

fn dot_scaled_portable(q: &[i8], sc: &[f32], aq: &[i8], ad: &[f32]) -> f32 {
    let mut acc = 0f32;
    for b in 0..q.len() / 32 {
        let (w, x) = (&q[b * 32..b * 32 + 32], &aq[b * 32..b * 32 + 32]);
        let mut s0 = 0i32;
        let mut s1 = 0i32;
        for i in 0..16 {
            s0 += w[i] as i32 * x[i] as i32;
            s1 += w[16 + i] as i32 * x[16 + i] as i32;
        }
        acc += ad[b] * (sc[2 * b] * s0 as f32 + sc[2 * b + 1] * s1 as f32);
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_scaled_neon(q: &[i8], sc: &[f32], aq: &[i8], ad: &[f32]) -> f32 {
    // SAFETY: Der Aufrufer hat NEON geprüft und stellt sicher, dass `q` und `aq`
    // mindestens `nb * 32`, `sc` `nb * 2` und `ad` `nb` Werte haben; alle Zugriffe bleiben darin.
    unsafe {
        use std::arch::aarch64::{
            vaddq_f32, vaddq_s32, vaddvq_f32, vcvtq_f32_s32, vdupq_n_f32, vfmaq_n_f32, vget_high_s8, vget_low_s8, vld1q_s8, vmull_s8,
            vpaddlq_s16,
        };
        let nb = q.len() / 32;
        let qp = q.as_ptr();
        let ap = aq.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        for b in 0..nb {
            let d = *ad.get_unchecked(b);
            // Zwei Gruppen zu je 16 Werten; i8·i8 passt in i16, je zwei Produkte in i32.
            let w0 = vld1q_s8(qp.add(b * 32));
            let x0 = vld1q_s8(ap.add(b * 32));
            let w1 = vld1q_s8(qp.add(b * 32 + 16));
            let x1 = vld1q_s8(ap.add(b * 32 + 16));
            let s0 = vaddq_s32(
                vpaddlq_s16(vmull_s8(vget_low_s8(w0), vget_low_s8(x0))),
                vpaddlq_s16(vmull_s8(vget_high_s8(w0), vget_high_s8(x0))),
            );
            let s1 = vaddq_s32(
                vpaddlq_s16(vmull_s8(vget_low_s8(w1), vget_low_s8(x1))),
                vpaddlq_s16(vmull_s8(vget_high_s8(w1), vget_high_s8(x1))),
            );
            acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(s0), *sc.get_unchecked(2 * b) * d);
            acc1 = vfmaq_n_f32(acc1, vcvtq_f32_s32(s1), *sc.get_unchecked(2 * b + 1) * d);
        }
        vaddvq_f32(vaddq_f32(acc0, acc1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_scaled_avx2(q: &[i8], sc: &[f32], aq: &[i8], ad: &[f32]) -> f32 {
    // SAFETY: Der Aufrufer hat AVX2 und FMA geprüft und stellt sicher, dass `q` und `aq`
    // mindestens `nb * 32`, `sc` `nb * 2` und `ad` `nb` Werte haben; alle Zugriffe bleiben darin.
    unsafe {
        use std::arch::x86_64::{
            __m256i, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehl_ps, _mm_set1_ps, _mm_shuffle_ps, _mm256_add_ps,
            _mm256_castps256_ps128, _mm256_cvtepi32_ps, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_si256,
            _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_set1_epi16, _mm256_setr_m128, _mm256_setzero_ps, _mm256_sign_epi8,
        };
        let nb = q.len() / 32;
        let ones = _mm256_set1_epi16(1);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let qp = q.as_ptr();
        let ap = aq.as_ptr();
        let mut b = 0;
        while b < nb {
            let w = _mm256_loadu_si256(qp.add(b * 32) as *const __m256i);
            let x = _mm256_loadu_si256(ap.add(b * 32) as *const __m256i);
            // i8·i8 über maddubs: |w| (vorzeichenlos) mal x mit dem Vorzeichen von w.
            let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
            let p32 = _mm256_madd_epi16(p16, ones);
            // Untere Hälfte: Gruppe 2b, obere: Gruppe 2b+1.
            let d = *ad.get_unchecked(b);
            let s = _mm256_setr_m128(
                _mm_set1_ps(*sc.get_unchecked(2 * b) * d),
                _mm_set1_ps(*sc.get_unchecked(2 * b + 1) * d),
            );
            if b & 1 == 0 {
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), s, acc0);
            } else {
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), s, acc1);
            }
            b += 1;
        }
        let acc = _mm256_add_ps(acc0, acc1);
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }
}

#[inline(always)]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    // 32 getrennte Summen: Der Compiler macht daraus vier unabhängige
    // Vektor-Summen, die sich nicht gegenseitig aufhalten (gemessen gut
    // doppelt so schnell wie eine einzige).
    const W: usize = 32;
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut s = [0f32; W];
    let (ca, cb) = (a.chunks_exact(W), b.chunks_exact(W));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for k in 0..W {
            s[k] += x[k] * y[k];
        }
    }
    let mut acc = 0f32;
    for k in 0..W / 2 {
        acc += s[k] + s[k + W / 2];
    }
    for (x, y) in ra.iter().zip(rb) {
        acc += x * y;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::f16::f32_to_f16;

    #[test]
    fn q8_0_roundtrip_and_dot() {
        // Eine Q8_0-Zeile von Hand bauen: d = 0.5, q = -16..16
        let mut row = Vec::new();
        row.extend_from_slice(&f32_to_f16(0.5).to_le_bytes());
        for i in 0..32 {
            row.push((i as i8 - 16) as u8);
        }
        let mut out = vec![0f32; 32];
        dequantize_row(GgmlType::Q8_0, &row, &mut out);
        assert_eq!(out[0], -8.0);
        assert_eq!(out[31], 7.5);

        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 10.0) / 7.0).collect();
        let a = Acts::new(&x, 1, true);
        let mut q = vec![0i8; 32];
        let mut sc = vec![0f32; 2];
        let mut mn = vec![0f32; 2];
        decode_row(GgmlType::Q8_0, &row, &mut q, &mut sc, &mut mn);
        let got = dot_decoded(&q, &sc, &mn, &a.q, &a.d, &a.s16);
        let want = dot_f32(&out, &x);
        assert!((got - want).abs() < 0.05 * want.abs().max(1.0), "{got} vs {want}");
    }
}

#[cfg(test)]
mod kernel_tests {
    use super::*;

    fn scalar(q: &[i8], sc: &[f32], aq: &[i8], ad: &[f32]) -> f32 {
        let mut acc = 0f32;
        for g in 0..q.len() / 16 {
            let s: i32 = (0..16).map(|i| q[g * 16 + i] as i32 * aq[g * 16 + i] as i32).sum();
            acc += ad[g / 2] * sc[g] * s as f32;
        }
        acc
    }

    #[test]
    fn detected_kernel_passes_self_test() {
        assert!(self_test(detect_kernel()), "{:?} weicht vom einfachen Code ab", detect_kernel());
        assert!(self_test(Kernel::Portable));
    }

    #[test]
    fn simd_dot_matches_scalar() {
        let mut seed = 7u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) as i32
        };
        for (lo, hi) in [(-128, 127), (-8, 7), (0, 15), (0, 3), (-32, 31)] {
            let n = 512;
            let q: Vec<i8> = (0..n).map(|_| (lo + rnd() % (hi - lo + 1)) as i8).collect();
            let aq: Vec<i8> = (0..n).map(|_| (rnd() % 255 - 127) as i8).collect();
            let sc: Vec<f32> = (0..n / 16).map(|_| (rnd() % 100) as f32 / 37.0).collect();
            let ad: Vec<f32> = (0..n / 32).map(|_| (rnd() % 100) as f32 / 53.0).collect();
            let want = scalar(&q, &sc, &aq, &ad);
            for k in [detect_kernel(), Kernel::Portable] {
                let got = dot_scaled_with(k, &q, &sc, &aq, &ad);
                assert!((got - want).abs() <= 1e-3 * want.abs().max(1.0), "{k:?} [{lo},{hi}]: {got} vs {want}");
            }
        }
    }
}
