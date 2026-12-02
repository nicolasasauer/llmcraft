//! Hardware erkennen und abschätzen, ob ein Modell hineinpasst.

mod fit;
mod monitor;
#[cfg(not(windows))]
mod unix;
#[cfg(windows)]
mod win;

pub use fit::*;
pub use monitor::*;

use llmc_core::Fact;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gpu {
    pub name: String,
    /// `amd`, `nvidia`, `intel` oder `unknown`.
    pub vendor: String,
    /// Woher die Werte stammen (z. B. `dxgi+pdh`, `nvidia-smi`, `sysfs`).
    pub source: String,
    pub vram_total_bytes: Fact<u64>,
    pub vram_used_bytes: Fact<u64>,
    /// Was die Karte im System-RAM belegt („Gemeinsamer GPU-Speicher“). Reicht
    /// der VRAM nicht, legt der Treiber den Rest oft still dort ab: Das Modell
    /// läuft dann um ein Vielfaches langsamer, ohne dass der VRAM auffällt.
    pub shared_used_bytes: Fact<u64>,
}

impl Gpu {
    pub fn vram_free_bytes(&self) -> Fact<u64> {
        match (self.vram_total_bytes.get(), self.vram_used_bytes.get()) {
            (Some(t), Some(u)) => Fact::known(t.saturating_sub(*u)),
            (Some(_), None) => Fact::unknown(
                self.vram_used_bytes.note.clone().unwrap_or_else(|| "Belegung nicht auslesbar".into()),
            ),
            _ => Fact::unknown("Grafikspeicher nicht auslesbar"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuReport {
    pub gpus: Vec<Gpu>,
    /// Gründe, falls keine oder nicht alle Quellen funktioniert haben.
    pub note: Option<String>,
}

impl GpuReport {
    /// Die Karte mit dem meisten eigenen VRAM gilt als Inferenz-GPU, nicht die
    /// erste der Liste (unter Windows oft die integrierte Grafik).
    pub fn primary(&self) -> Option<&Gpu> {
        self.gpus.iter().max_by_key(|g| g.vram_total_bytes.get().copied().unwrap_or(0))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Memory {
    pub total_bytes: Fact<u64>,
    pub available_bytes: Fact<u64>,
}

pub fn gpus() -> GpuReport {
    #[cfg(windows)]
    {
        win::gpus()
    }
    #[cfg(not(windows))]
    {
        unix::gpus()
    }
}

pub fn memory() -> Memory {
    #[cfg(windows)]
    {
        win::memory()
    }
    #[cfg(not(windows))]
    {
        unix::memory()
    }
}

pub(crate) fn vendor_name(id: u32) -> &'static str {
    match id {
        0x1002 | 0x1022 => "amd",
        0x10DE => "nvidia",
        0x8086 => "intel",
        _ => "unknown",
    }
}
