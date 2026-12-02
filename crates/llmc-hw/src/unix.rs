//! GPU und RAM unter Linux (und eingeschränkt macOS).
//!
//! Quellen der Reihe nach: `nvidia-smi`, dann AMD über sysfs
//! (`mem_info_vram_total/used`, `mem_info_gtt_used`).

use crate::{Gpu, GpuReport, Memory};
use llmc_core::Fact;
use std::process::Command;

fn nvidia_smi() -> Result<Vec<Gpu>, String> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"])
        .output()
        .map_err(|e| format!("nvidia-smi: {e}"))?;
    if !out.status.success() {
        return Err(format!("nvidia-smi: Exit {}", out.status));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    Ok(text
        .lines()
        .filter_map(|l| {
            let mut p = l.split(',').map(str::trim);
            let name = p.next()?.to_string();
            let mib = |s: Option<&str>| s.and_then(|v| v.parse::<u64>().ok()).map(|v| v * 1024 * 1024);
            let total = mib(p.next());
            let used = mib(p.next());
            Some(Gpu {
                name,
                vendor: "nvidia".into(),
                source: "nvidia-smi".into(),
                vram_total_bytes: Fact::from_option(total, "nvidia-smi ohne Gesamtspeicher"),
                vram_used_bytes: Fact::from_option(used, "nvidia-smi ohne Belegung"),
                shared_used_bytes: Fact::unsupported("nvidia-smi meldet keinen geteilten Speicher"),
            })
        })
        .collect())
}

fn amd_sysfs() -> Result<Vec<Gpu>, String> {
    let mut out = Vec::new();
    let entries = std::fs::read_dir("/sys/class/drm").map_err(|e| format!("/sys/class/drm: {e}"))?;
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let dev = e.path().join("device");
        let read = |f: &str| std::fs::read_to_string(dev.join(f)).ok().and_then(|s| s.trim().parse::<u64>().ok());
        let Some(total) = read("mem_info_vram_total") else { continue };
        let product = std::fs::read_to_string(dev.join("product_name"))
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| format!("AMD GPU ({name})"));
        out.push(Gpu {
            name: product,
            vendor: "amd".into(),
            source: "sysfs".into(),
            vram_total_bytes: Fact::known(total),
            vram_used_bytes: Fact::from_option(read("mem_info_vram_used"), "mem_info_vram_used fehlt"),
            shared_used_bytes: Fact::from_option(read("mem_info_gtt_used"), "mem_info_gtt_used fehlt"),
        });
    }
    Ok(out)
}

pub fn gpus() -> GpuReport {
    let mut notes = Vec::new();
    let mut gpus = Vec::new();
    match nvidia_smi() {
        Ok(g) => gpus.extend(g),
        Err(e) => notes.push(e),
    }
    match amd_sysfs() {
        Ok(g) => gpus.extend(g),
        Err(e) => notes.push(e),
    }
    let note = if gpus.is_empty() { Some(notes.join("; ")) } else { None };
    GpuReport { gpus, note }
}

pub fn memory() -> Memory {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        let n = "/proc/meminfo nicht lesbar";
        return Memory { total_bytes: Fact::unknown(n), available_bytes: Fact::unknown(n) };
    };
    let field = |key: &str| {
        text.lines()
            .find(|l| l.starts_with(key))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .map(|kib| kib * 1024)
    };
    Memory {
        total_bytes: Fact::from_option(field("MemTotal:"), "MemTotal fehlt"),
        available_bytes: Fact::from_option(field("MemAvailable:"), "MemAvailable fehlt"),
    }
}
