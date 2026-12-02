//! `hub.starters`: a short, hand-picked list of models to begin with, and which
//! of them suits this computer.
//!
//! The list is part of the program, not fetched: what LLM Craft suggests stays
//! reviewable. Every entry has a permissive licence and an architecture the
//! built-in engine runs. Sizes are approximate; `hub.files` gives the exact ones.

use crate::fit::{Compute, HwSnapshot, hw_snapshot, local_compute};
use crate::{CmdError, Ctx, Effect, command, schema};
use llmc_hw::Verdict;
use serde::{Deserialize, Serialize};
use serde_json::json;

const GIB: u64 = 1 << 30;
/// On the CPU, models above this many billion parameters answer too slowly to recommend.
const CPU_PARAMETER_LIMIT: f64 = 4.5;

/// What a starter model is good for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StarterClass {
    /// Small and quick, also on a laptop without a graphics card.
    Fast,
    /// A good middle: noticeably better answers, still modest in memory.
    Balanced,
    /// Better answers, for a graphics card with 8 GB or more.
    Strong,
    /// The best answers of the list, for a graphics card with 12 GB or more.
    Strongest,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Starter {
    pub class: StarterClass,
    pub name: &'static str,
    /// The Hugging Face repo to download from.
    pub repo: &'static str,
    pub quant: &'static str,
    /// Billions of parameters.
    pub parameters: f64,
    /// Size of the download, approximately.
    pub approx_bytes: u64,
    pub license: &'static str,
    /// Whether the model shows its reasoning before it answers.
    pub reasoning: bool,
}

/// The starters, the smallest first.
pub const STARTERS: [Starter; 4] = [
    Starter {
        class: StarterClass::Fast,
        name: "Qwen2.5 1.5B Instruct",
        repo: "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        quant: "Q4_K_M",
        parameters: 1.5,
        approx_bytes: GIB + GIB / 8,
        license: "Apache-2.0",
        reasoning: false,
    },
    Starter {
        class: StarterClass::Balanced,
        name: "Qwen3 4B",
        repo: "unsloth/Qwen3-4B-GGUF",
        quant: "Q4_K_M",
        parameters: 4.0,
        approx_bytes: 2 * GIB + GIB / 2,
        license: "Apache-2.0",
        reasoning: true,
    },
    Starter {
        class: StarterClass::Strong,
        name: "Qwen3 8B",
        repo: "unsloth/Qwen3-8B-GGUF",
        quant: "Q4_K_M",
        parameters: 8.2,
        approx_bytes: 5 * GIB,
        license: "Apache-2.0",
        reasoning: true,
    },
    Starter {
        class: StarterClass::Strongest,
        name: "Qwen3 14B",
        repo: "unsloth/Qwen3-14B-GGUF",
        quant: "Q4_K_M",
        parameters: 14.8,
        approx_bytes: 9 * GIB,
        license: "Apache-2.0",
        reasoning: true,
    },
];

#[derive(Debug, Clone, Serialize)]
pub struct StarterEntry {
    #[serde(flatten)]
    pub starter: Starter,
    /// A rough verdict from the approximate size; `hub.files` has the exact check.
    pub verdict: Verdict,
    /// The one to take on this computer.
    pub recommended: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Starters {
    /// Where a downloaded model would compute on this machine.
    pub compute: Compute,
    pub hardware: HwSnapshot,
    pub models: Vec<StarterEntry>,
}

/// A rough verdict without the file's header: the download, a fifth on top for
/// the KV cache and buffers, against the free memory of the kind that is used.
fn rough_verdict(s: &Starter, compute: Compute, hw: &HwSnapshot) -> Verdict {
    let need = s.approx_bytes + s.approx_bytes / 5 + GIB / 2;
    let (free, reserve) = match compute {
        Compute::Gpu => (hw.vram_free.get(), 0.9),
        Compute::Cpu => (hw.ram_available.get(), 0.8),
    };
    match free {
        None => Verdict::NotEstimable,
        Some(&free) if need as f64 <= free as f64 * reserve => Verdict::Fits,
        Some(&free) if need <= free => Verdict::Tight,
        Some(_) if compute == Compute::Gpu && hw.ram_available.get().is_some_and(|&ram| need <= free.copied().unwrap_or(0) + ram) => {
            Verdict::PartialCpu
        }
        Some(_) => Verdict::TooLarge,
    }
}

/// Rates the starters for a machine: the largest that fits is recommended; on
/// the CPU only up to a size that still answers at a usable speed.
pub fn rate(compute: Compute, hw: &HwSnapshot) -> Vec<StarterEntry> {
    let mut models: Vec<StarterEntry> =
        STARTERS.iter().map(|s| StarterEntry { starter: *s, verdict: rough_verdict(s, compute, hw), recommended: false }).collect();
    let usable = |e: &StarterEntry| e.verdict == Verdict::Fits && (compute == Compute::Gpu || e.starter.parameters <= CPU_PARAMETER_LIMIT);
    let pick = models.iter().rposition(usable).or_else(|| {
        // Nothing is known to fit comfortably (tight, or memory unknown): the smallest that is not
        // too large is the safe start. When everything is too large, nothing is recommended.
        models.iter().position(|e| e.verdict != Verdict::TooLarge)
    });
    if let Some(e) = pick.and_then(|i| models.get_mut(i)) {
        e.recommended = true;
    }
    models
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StartersArgs {}

pub async fn starters(ctx: &Ctx, _args: StartersArgs) -> Result<Starters, CmdError> {
    let hardware = hw_snapshot().await?;
    let compute = local_compute(ctx, &hardware).await;
    Ok(Starters { compute, models: rate(compute, &hardware), hardware })
}

command!(
    Cmd,
    "hub.starters",
    "Models to start with",
    "A short hand-picked list of models to begin with (permissive licences, architectures the built-in engine runs), each with a rough verdict for this computer; one is marked recommended. Download one with hub.pull and its repo.",
    Effect::Read,
    schema::object(json!({}), &[]),
    starters
);

#[cfg(test)]
mod tests {
    use super::*;
    use llmc_core::Fact;

    fn hw(vram_free: Option<u64>, ram: u64) -> HwSnapshot {
        HwSnapshot {
            gpu: vram_free.map(|_| "Test GPU".to_string()),
            vram_total: Fact::from_option(vram_free, "no GPU"),
            vram_free: Fact::from_option(vram_free, "no GPU"),
            ram_available: Fact::known(ram),
        }
    }

    fn recommended(compute: Compute, hw: &HwSnapshot) -> Starter {
        let models = rate(compute, hw);
        let picks: Vec<&StarterEntry> = models.iter().filter(|e| e.recommended).collect();
        assert_eq!(picks.len(), 1, "exactly one starter is recommended");
        picks[0].starter
    }

    #[test]
    fn a_bigger_graphics_card_gets_a_bigger_model() {
        let small = recommended(Compute::Gpu, &hw(Some(4 * GIB), 16 * GIB));
        let large = recommended(Compute::Gpu, &hw(Some(16 * GIB), 32 * GIB));
        assert!(large.parameters > small.parameters);
    }

    #[test]
    fn on_the_cpu_plenty_of_memory_still_does_not_recommend_a_slow_giant() {
        let pick = recommended(Compute::Cpu, &hw(None, 64 * GIB));
        assert!(pick.parameters <= CPU_PARAMETER_LIMIT);
    }

    #[test]
    fn nothing_is_recommended_when_nothing_fits() {
        let models = rate(Compute::Cpu, &hw(None, GIB));
        assert!(models.iter().all(|e| !e.recommended && e.verdict == Verdict::TooLarge));
    }
}
