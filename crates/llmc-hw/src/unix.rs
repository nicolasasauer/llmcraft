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
    // Sortiert, damit amd_utilization dieselbe Reihenfolge sieht.
    let mut entries: Vec<_> = entries.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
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

// ---------------------------------------------------------------------------
// Laufende Messung: CPU, GPU-Last und Verbrauch je Prozess
// ---------------------------------------------------------------------------
//
// CPU aus `/proc/stat`, Prozesse aus `/proc/<pid>/stat` und `/status`.
// GPU-Last: NVIDIA über `nvidia-smi`, AMD über `gpu_busy_percent` in sysfs.
// Grafikspeicher je Prozess gibt es nur für NVIDIA-Rechenprozesse.
// Unter macOS fehlt `/proc`; dort bleiben die Werte unbekannt mit Grund.

use crate::monitor::{process_role, Cpu, GpuLoad, ProcessUsage, RawLoad};
use std::collections::HashMap;
use std::time::Instant;

/// Takte je Sekunde in `/proc/<pid>/stat` (USER_HZ). Unter Linux praktisch
/// immer 100; ohne libc nicht abfragbar.
const USER_HZ: f64 = 100.0;

/// (beschäftigt, gesamt) in Takten, je Zeile `cpu` und `cpuN` aus `/proc/stat`.
fn cpu_times() -> Result<Vec<(String, u64, u64)>, String> {
    let text = std::fs::read_to_string("/proc/stat").map_err(|e| format!("/proc/stat: {e}"))?;
    Ok(text
        .lines()
        .filter(|l| l.starts_with("cpu"))
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            let name = it.next()?.to_string();
            let v: Vec<u64> = it.filter_map(|x| x.parse().ok()).collect();
            if v.len() < 4 {
                return None;
            }
            // user nice system idle iowait irq softirq steal …; guest ist in user enthalten.
            let total: u64 = v.iter().take(8).sum();
            let idle = v[3] + v.get(4).copied().unwrap_or(0);
            Some((name, total - idle, total))
        })
        .collect())
}

/// Takte (utime + stime) und Name je Prozess.
fn process_times() -> HashMap<u32, (String, u64)> {
    let mut out = HashMap::new();
    let Ok(dir) = std::fs::read_dir("/proc") else { return out };
    for e in dir.flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else { continue };
        let Ok(stat) = std::fs::read_to_string(e.path().join("stat")) else { continue };
        let (Some(open), Some(close)) = (stat.find('('), stat.rfind(')')) else { continue };
        let name = stat[open + 1..close].to_string();
        let rest: Vec<&str> = stat[close + 1..].split_whitespace().collect();
        let tick = |i: usize| rest.get(i).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        out.insert(pid, (name, tick(11) + tick(12)));
    }
    out
}

fn rss_bytes(pid: u32) -> Option<u64> {
    let text = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let line = text.lines().find(|l| l.starts_with("VmRSS:"))?;
    line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kib| kib * 1024)
}

/// Last je NVIDIA-Karte in der Reihenfolge von `nvidia-smi`.
fn nvidia_utilization() -> Result<Vec<f64>, String> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"])
        .output()
        .map_err(|e| format!("nvidia-smi: {e}"))?;
    if !out.status.success() {
        return Err(format!("nvidia-smi: Exit {}", out.status));
    }
    Ok(String::from_utf8_lossy(&out.stdout).lines().filter_map(|l| l.trim().parse().ok()).collect())
}

/// Grafikspeicher je Rechenprozess (nur NVIDIA).
fn nvidia_process_memory() -> Result<HashMap<u32, u64>, String> {
    let out = Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        .output()
        .map_err(|e| format!("nvidia-smi: {e}"))?;
    if !out.status.success() {
        return Err(format!("nvidia-smi: Exit {}", out.status));
    }
    let mut m = HashMap::new();
    for l in String::from_utf8_lossy(&out.stdout).lines() {
        let mut p = l.split(',').map(str::trim);
        if let (Some(Ok(pid)), Some(Ok(mib))) = (p.next().map(str::parse::<u32>), p.next().map(str::parse::<u64>)) {
            *m.entry(pid).or_default() += mib * 1024 * 1024;
        }
    }
    Ok(m)
}

/// Last je AMD-Karte in der Reihenfolge von [`amd_sysfs`].
fn amd_utilization() -> Vec<Option<f64>> {
    let Ok(entries) = std::fs::read_dir("/sys/class/drm") else { return Vec::new() };
    let mut cards: Vec<_> = entries
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("card") && !n.contains('-'))
        .collect();
    cards.sort();
    let mut out = Vec::new();
    // Gleiche Auswahl wie amd_sysfs: nur Karten mit mem_info_vram_total.
    for name in cards {
        let dev = std::path::Path::new("/sys/class/drm").join(&name).join("device");
        if !dev.join("mem_info_vram_total").exists() {
            continue;
        }
        out.push(std::fs::read_to_string(dev.join("gpu_busy_percent")).ok().and_then(|s| s.trim().parse().ok()));
    }
    out
}

pub(crate) struct LoadSampler {
    cores: usize,
    last_cpu: Result<Vec<(String, u64, u64)>, String>,
    last_procs: HashMap<u32, (String, u64)>,
    last_at: Instant,
}

impl LoadSampler {
    pub fn new() -> Self {
        Self {
            cores: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
            last_cpu: cpu_times(),
            last_procs: process_times(),
            last_at: Instant::now(),
        }
    }

    pub fn sample(&mut self) -> RawLoad {
        let mut notes = Vec::new();
        let now = Instant::now();
        let secs = now.duration_since(self.last_at).as_secs_f64().max(1e-3);

        // CPU gesamt und je Kern.
        let cpu_now = cpu_times();
        let cpu = match (&self.last_cpu, &cpu_now) {
            (Ok(before), Ok(after)) => {
                let pct = |name: &str| {
                    let (_, b0, t0) = before.iter().find(|(n, ..)| n == name)?;
                    let (_, b1, t1) = after.iter().find(|(n, ..)| n == name)?;
                    let dt = t1.saturating_sub(*t0);
                    (dt > 0).then(|| (b1.saturating_sub(*b0) as f64 / dt as f64 * 100.0).clamp(0.0, 100.0))
                };
                let mut per_core: Vec<(usize, f64)> = after
                    .iter()
                    .filter_map(|(n, ..)| Some((n.strip_prefix("cpu")?.parse().ok()?, pct(n)?)))
                    .collect();
                per_core.sort_by_key(|(i, _)| *i);
                Cpu {
                    logical_cores: self.cores,
                    total_percent: Fact::from_option(pct("cpu"), "noch kein zweiter Messpunkt"),
                    per_core_percent: per_core.into_iter().map(|(_, v)| v).collect(),
                }
            }
            (_, Err(e)) | (Err(e), _) => {
                notes.push(e.clone());
                Cpu { logical_cores: self.cores, total_percent: Fact::unknown(e.clone()), per_core_percent: Vec::new() }
            }
        };

        // GPU-Last: gleiche Reihenfolge wie gpus(): erst NVIDIA, dann AMD.
        let report = gpus();
        if let Some(n) = &report.note {
            notes.push(n.clone());
        }
        let nv_util = nvidia_utilization();
        let amd_util = amd_utilization();
        let (mut nv_i, mut amd_i) = (0, 0);
        let gpus = report
            .gpus
            .into_iter()
            .map(|gpu| {
                let utilization_percent = match gpu.source.as_str() {
                    "nvidia-smi" => {
                        let v = nv_util.as_ref().ok().and_then(|u| u.get(nv_i).copied());
                        nv_i += 1;
                        Fact::from_option(v, "nvidia-smi meldet keine Last")
                    }
                    "sysfs" => {
                        let v = amd_util.get(amd_i).copied().flatten();
                        amd_i += 1;
                        Fact::from_option(v, "gpu_busy_percent fehlt")
                    }
                    _ => Fact::unsupported("keine Quelle für die Last"),
                };
                GpuLoad { gpu, utilization_percent }
            })
            .collect();

        // Prozesse.
        let procs_now = process_times();
        let nv_mem = nvidia_process_memory();
        let mut processes = Vec::new();
        if procs_now.is_empty() {
            notes.push("/proc nicht lesbar: keine Werte je Prozess".into());
        }
        for (pid, (name, ticks)) in &procs_now {
            let cpu_percent = match self.last_procs.get(pid) {
                Some((_, before)) => Fact::known(
                    (ticks.saturating_sub(*before) as f64 / USER_HZ / secs / self.cores as f64 * 100.0).clamp(0.0, 100.0),
                ),
                None => Fact::unknown("neuer Prozess, noch kein zweiter Messpunkt"),
            };
            let vram_bytes = match &nv_mem {
                Ok(m) => match m.get(pid) {
                    Some(&b) => Fact::known(b),
                    None => Fact::unsupported("nvidia-smi nennt nur Rechenprozesse"),
                },
                Err(_) => Fact::unsupported("Grafikspeicher je Prozess nur mit nvidia-smi"),
            };
            processes.push(ProcessUsage {
                pid: *pid,
                name: name.clone(),
                count: 1,
                role: process_role(name, *pid),
                cpu_percent,
                gpu_percent: Fact::unsupported("GPU-Last je Prozess unter Linux noch nicht gemessen"),
                vram_bytes,
                shared_bytes: Fact::unsupported("unter Linux nicht je Prozess messbar"),
                ram_bytes: Fact::from_option(rss_bytes(*pid), "VmRSS nicht lesbar"),
            });
        }

        self.last_cpu = cpu_now;
        self.last_procs = procs_now;
        self.last_at = now;
        RawLoad { cpu, gpus, processes, notes }
    }
}
