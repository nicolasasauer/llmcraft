//! Speicherschätzung: passt ein Modell in den Grafikspeicher?
//!
//! Gewichte (Dateigröße) + KV-Cache (Bytes pro Token × Kontext) + Puffer.
//! Das Ergebnis ist eine ehrliche Ampel: „passt“, „knapp“, „teilweise auf der
//! CPU“, „zu groß“ oder „nicht abschätzbar“ mit Grund.

use llmc_core::Fact;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Fits,
    Tight,
    PartialCpu,
    TooLarge,
    NotEstimable,
}

impl Verdict {
    /// Englischer Name des Urteils; die Oberflächen übersetzen ihn (`llmc-l10n`).
    pub fn label(self) -> &'static str {
        match self {
            Verdict::Fits => "fits",
            Verdict::Tight => "tight",
            Verdict::PartialCpu => "partly on the CPU",
            Verdict::TooLarge => "too large",
            Verdict::NotEstimable => "not estimable",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct FitInput {
    pub weights_bytes: u64,
    pub kv_bytes_per_token: Fact<f64>,
    pub context_length: u64,
    pub vram_free_bytes: Fact<u64>,
    pub ram_available_bytes: Fact<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FitReport {
    pub weights_bytes: u64,
    pub kv_cache_bytes: Fact<u64>,
    /// Rechenpuffer, grob geschätzt.
    pub overhead_bytes: Fact<u64>,
    pub total_bytes: Fact<u64>,
    pub vram_free_bytes: Fact<u64>,
    /// Anteil, der auf die GPU passt (1.0 = alles).
    pub gpu_fraction: Fact<f64>,
    pub verdict: Verdict,
    pub reason: Option<String>,
}

/// Puffer für Rechenzwischenspeicher: 10 % von Gewichten + Cache, mindestens 512 MiB.
fn overhead(weights: u64, kv: u64) -> u64 {
    ((weights + kv) / 10).max(512 * 1024 * 1024)
}

pub fn estimate(input: &FitInput) -> FitReport {
    let kv = input.kv_bytes_per_token.clone().map(|b| (b * input.context_length as f64).round() as u64);
    let mut kv_cache_bytes = kv.clone();
    if let Some(n) = &input.kv_bytes_per_token.note {
        kv_cache_bytes.note = Some(n.clone());
    }

    let Some(&kv_bytes) = kv.get() else {
        return FitReport {
            weights_bytes: input.weights_bytes,
            kv_cache_bytes,
            overhead_bytes: Fact::unknown("ohne KV-Cache keine Gesamtschätzung"),
            total_bytes: Fact::unknown("KV-Cache nicht abschätzbar"),
            vram_free_bytes: input.vram_free_bytes.clone(),
            gpu_fraction: Fact::unknown("KV-Cache nicht abschätzbar"),
            verdict: Verdict::NotEstimable,
            reason: Some(format!("KV-Cache nicht abschätzbar: {}", input.kv_bytes_per_token.note.clone().unwrap_or_default())),
        };
    };

    let ov = overhead(input.weights_bytes, kv_bytes);
    let total = input.weights_bytes + kv_bytes + ov;
    let base = FitReport {
        weights_bytes: input.weights_bytes,
        kv_cache_bytes,
        overhead_bytes: Fact::known_with_note(ov, "Schätzung"),
        total_bytes: Fact::known(total),
        vram_free_bytes: input.vram_free_bytes.clone(),
        gpu_fraction: Fact::unknown("freier Grafikspeicher unbekannt"),
        verdict: Verdict::NotEstimable,
        reason: None,
    };

    let Some(&free) = input.vram_free_bytes.get() else {
        return FitReport {
            reason: Some(format!("freier Grafikspeicher unbekannt: {}", input.vram_free_bytes.note.clone().unwrap_or_default())),
            ..base
        };
    };

    let fraction = if total == 0 { 1.0 } else { (free as f64 / total as f64).min(1.0) };
    let (verdict, reason) = if (total as f64) <= free as f64 * 0.9 {
        (Verdict::Fits, None)
    } else if total <= free {
        (Verdict::Tight, Some("weniger als 10 % Reserve; andere Programme können den Rest belegen".into()))
    } else {
        let rest = total - free;
        match input.ram_available_bytes.get() {
            Some(&ram) if rest <= ram => {
                (Verdict::PartialCpu, Some(format!("etwa {:.0} % auf der GPU, der Rest im Arbeitsspeicher: deutlich langsamer", fraction * 100.0)))
            }
            Some(_) => (Verdict::TooLarge, Some("passt weder in Grafik- noch in Arbeitsspeicher".into())),
            None => (Verdict::PartialCpu, Some("passt nicht ganz in den Grafikspeicher; freier Arbeitsspeicher unbekannt".into())),
        }
    };
    FitReport { gpu_fraction: Fact::known(fraction), verdict, reason, ..base }
}

/// Dieselbe Schätzung für ein Modell, das ganz auf der CPU rechnet: Gewichte,
/// KV-Cache und Puffer müssen in den freien Arbeitsspeicher passen. Der
/// Grafikspeicher spielt keine Rolle; `gpu_fraction` ist 0.
pub fn estimate_cpu(input: &FitInput) -> FitReport {
    let kv = input.kv_bytes_per_token.clone().map(|b| (b * input.context_length as f64).round() as u64);
    let mut kv_cache_bytes = kv.clone();
    if let Some(n) = &input.kv_bytes_per_token.note {
        kv_cache_bytes.note = Some(n.clone());
    }
    let on_cpu = || Fact::known_with_note(0.0, "rechnet auf der CPU");

    let Some(&kv_bytes) = kv.get() else {
        return FitReport {
            weights_bytes: input.weights_bytes,
            kv_cache_bytes,
            overhead_bytes: Fact::unknown("ohne KV-Cache keine Gesamtschätzung"),
            total_bytes: Fact::unknown("KV-Cache nicht abschätzbar"),
            vram_free_bytes: input.vram_free_bytes.clone(),
            gpu_fraction: on_cpu(),
            verdict: Verdict::NotEstimable,
            reason: Some(format!("KV-Cache nicht abschätzbar: {}", input.kv_bytes_per_token.note.clone().unwrap_or_default())),
        };
    };
    let ov = overhead(input.weights_bytes, kv_bytes);
    let total = input.weights_bytes + kv_bytes + ov;
    let base = FitReport {
        weights_bytes: input.weights_bytes,
        kv_cache_bytes,
        overhead_bytes: Fact::known_with_note(ov, "Schätzung"),
        total_bytes: Fact::known(total),
        vram_free_bytes: input.vram_free_bytes.clone(),
        gpu_fraction: on_cpu(),
        verdict: Verdict::NotEstimable,
        reason: None,
    };
    let Some(&ram) = input.ram_available_bytes.get() else {
        return FitReport {
            reason: Some(format!("freier Arbeitsspeicher unbekannt: {}", input.ram_available_bytes.note.clone().unwrap_or_default())),
            ..base
        };
    };
    let (verdict, reason) = if (total as f64) <= ram as f64 * 0.8 {
        (Verdict::Fits, None)
    } else if total <= ram {
        (Verdict::Tight, Some("weniger als 20 % Arbeitsspeicher bleiben frei; das System kann auslagern und langsam werden".into()))
    } else {
        (Verdict::TooLarge, Some("passt nicht in den freien Arbeitsspeicher".into()))
    };
    FitReport { verdict, reason, ..base }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn input(weights: u64, free: u64) -> FitInput {
        FitInput {
            weights_bytes: weights,
            kv_bytes_per_token: Fact::known(131072.0),
            context_length: 8192,
            vram_free_bytes: Fact::known(free),
            ram_available_bytes: Fact::known(32 * GIB),
        }
    }

    #[test]
    fn eight_b_q4_fits_in_eight_gib() {
        // 4.9 GB Gewichte + 1 GiB KV + Puffer < 90 % von 8 GiB
        let r = estimate(&input(4_900_000_000, 8 * GIB));
        assert_eq!(r.verdict, Verdict::Fits);
        assert_eq!(*r.kv_cache_bytes.get().unwrap(), GIB);
    }

    #[test]
    fn too_big_spills_to_cpu() {
        let r = estimate(&input(20 * GIB, 8 * GIB));
        assert_eq!(r.verdict, Verdict::PartialCpu);
        assert!(*r.gpu_fraction.get().unwrap() < 0.4);
    }

    #[test]
    fn on_the_cpu_main_memory_decides_not_graphics_memory() {
        // 4 GiB Grafikspeicher wären zu wenig, 32 GiB Arbeitsspeicher reichen.
        let small_gpu = input(8 * GIB, 4 * GIB);
        assert_eq!(estimate_cpu(&small_gpu).verdict, Verdict::Fits);
        let mut little_ram = input(8 * GIB, 24 * GIB);
        little_ram.ram_available_bytes = Fact::known(6 * GIB);
        assert_eq!(estimate_cpu(&little_ram).verdict, Verdict::TooLarge);
    }

    #[test]
    fn unknown_vram_is_not_a_zero() {
        let mut i = input(4 * GIB, 0);
        i.vram_free_bytes = Fact::unknown("Leistungsindikator fehlt");
        let r = estimate(&i);
        assert_eq!(r.verdict, Verdict::NotEstimable);
        assert!(r.reason.unwrap().contains("Leistungsindikator fehlt"));
    }
}
