//! Das nächste Token wählen: Temperatur, top-k, top-p, min-p, Wiederholungsstrafe.

#[derive(Debug, Clone)]
pub struct SamplerConfig {
    /// 0 = immer das wahrscheinlichste Token.
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    /// So viele letzte Tokens zählen für die Wiederholungsstrafe.
    pub repeat_last_n: usize,
    /// `None`: bei jedem Lauf anders.
    pub seed: Option<u64>,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        // Vorgaben wie bei llama.cpp.
        Self { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05, repeat_penalty: 1.0, repeat_last_n: 64, seed: None }
    }
}

pub struct Sampler {
    cfg: SamplerConfig,
    rng: u64,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = cfg.seed.unwrap_or_else(|| {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1)
        });
        Self { cfg, rng: seed }
    }

    fn next_f32(&mut self) -> f32 {
        // splitmix64
        self.rng = self.rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        let mut logits = logits.to_vec();
        if self.cfg.repeat_penalty != 1.0 {
            let start = history.len().saturating_sub(self.cfg.repeat_last_n);
            let mut seen = std::collections::HashSet::new();
            for &t in &history[start..] {
                if seen.insert(t) {
                    if let Some(l) = logits.get_mut(t as usize) {
                        *l = if *l > 0.0 { *l / self.cfg.repeat_penalty } else { *l * self.cfg.repeat_penalty };
                    }
                }
            }
        }
        if self.cfg.temperature <= 0.0 {
            return argmax(&logits);
        }

        let mut cand: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &l)| (i as u32, l)).collect();
        let k = if self.cfg.top_k == 0 { cand.len() } else { self.cfg.top_k.min(cand.len()) };
        if k < cand.len() {
            cand.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            cand.truncate(k);
        }
        cand.sort_by(|a, b| b.1.total_cmp(&a.1));

        // Wahrscheinlichkeiten (vor der Temperatur, wie min-p/top-p in llama.cpp nach top-k).
        let probs = |c: &[(u32, f32)], temp: f32| -> Vec<f32> {
            let max = c[0].1;
            let e: Vec<f32> = c.iter().map(|(_, l)| ((l - max) / temp).exp()).collect();
            let s: f32 = e.iter().sum();
            e.into_iter().map(|v| v / s).collect()
        };

        if self.cfg.top_p < 1.0 {
            let p = probs(&cand, 1.0);
            let mut acc = 0.0;
            let mut keep = cand.len();
            for (i, pi) in p.iter().enumerate() {
                acc += pi;
                if acc >= self.cfg.top_p {
                    keep = i + 1;
                    break;
                }
            }
            cand.truncate(keep.max(1));
        }
        if self.cfg.min_p > 0.0 {
            let p = probs(&cand, 1.0);
            let thr = p[0] * self.cfg.min_p;
            let keep = p.iter().take_while(|&&pi| pi >= thr).count().max(1);
            cand.truncate(keep);
        }

        let p = probs(&cand, self.cfg.temperature);
        let r = self.next_f32();
        let mut acc = 0.0;
        for (i, pi) in p.iter().enumerate() {
            acc += pi;
            if r < acc {
                return cand[i].0;
            }
        }
        cand.last().map(|c| c.0).unwrap_or(0)
    }
}

pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_seeded() {
        let logits = [0.1, 2.0, 0.5, 1.9];
        let mut s = Sampler::new(SamplerConfig { temperature: 0.0, ..Default::default() });
        assert_eq!(s.sample(&logits, &[]), 1);
        let cfg = SamplerConfig { seed: Some(42), min_p: 0.3, ..Default::default() };
        let a: Vec<u32> = {
            let mut s = Sampler::new(cfg.clone());
            (0..20).map(|_| s.sample(&logits, &[])).collect()
        };
        let b: Vec<u32> = {
            let mut s = Sampler::new(cfg);
            (0..20).map(|_| s.sample(&logits, &[])).collect()
        };
        assert_eq!(a, b, "gleicher Seed, gleiche Folge");
        assert!(a.iter().all(|&t| t == 1 || t == 3), "min-p schneidet unwahrscheinliche Tokens ab: {a:?}");
    }
}
