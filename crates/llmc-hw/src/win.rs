//! GPU und RAM unter Windows, ohne Fremdwerkzeug.
//!
//! DXGI liefert Name, Hersteller, Gesamt-VRAM und die Adapter-LUID. Die
//! Leistungsindikatoren (PDH) liefern die aktuelle Belegung je LUID, dieselben
//! Zahlen, die der Task-Manager zeigt. Erst die LUID macht die Zuordnung sicher.

use crate::{vendor_name, Gpu, GpuReport, Memory};
use llmc_core::Fact;
use std::collections::HashMap;
use windows::core::{w, PCWSTR};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_ERROR_NOT_FOUND};
use windows::Win32::System::Performance::{
    PdhAddEnglishCounterW, PdhCloseQuery, PdhCollectQueryData, PdhGetFormattedCounterArrayW, PdhOpenQueryW,
    PDH_FMT_COUNTERVALUE_ITEM_W, PDH_FMT_LARGE, PDH_HCOUNTER, PDH_HQUERY, PDH_MORE_DATA,
};
use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

struct Adapter {
    name: String,
    vendor: &'static str,
    vram_total: u64,
    luid: String,
}

fn adapters() -> Result<Vec<Adapter>, String> {
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.map_err(|e| format!("DXGI: {e}"))?;
    let mut out = Vec::new();
    for i in 0.. {
        let adapter = match unsafe { factory.EnumAdapters1(i) } {
            Ok(a) => a,
            Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(e) => return Err(format!("DXGI EnumAdapters1: {e}")),
        };
        let desc = unsafe { adapter.GetDesc1() }.map_err(|e| format!("DXGI GetDesc1: {e}"))?;
        if desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
            continue;
        }
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..len]).trim().to_string();
        let luid = format!("luid_0x{:08x}_0x{:08x}", desc.AdapterLuid.HighPart as u32, desc.AdapterLuid.LowPart);
        out.push(Adapter {
            name,
            vendor: vendor_name(desc.VendorId),
            vram_total: desc.DedicatedVideoMemory as u64,
            luid,
        });
    }
    Ok(out)
}

/// Liest einen PDH-Zähler mit `*`-Instanz: Instanzname (klein) → Wert.
fn pdh_instances(path: PCWSTR) -> Result<HashMap<String, i64>, String> {
    unsafe {
        let mut query = PDH_HQUERY::default();
        let rc = PdhOpenQueryW(PCWSTR::null(), 0, &mut query);
        if rc != 0 {
            return Err(format!("PdhOpenQuery: 0x{rc:08x}"));
        }
        let result = (|| {
            let mut counter = PDH_HCOUNTER::default();
            let rc = PdhAddEnglishCounterW(query, path, 0, &mut counter);
            if rc != 0 {
                return Err(format!("Leistungsindikator nicht verfügbar (0x{rc:08x})"));
            }
            let rc = PdhCollectQueryData(query);
            if rc != 0 {
                return Err(format!("PdhCollectQueryData: 0x{rc:08x}"));
            }
            let mut size = 0u32;
            let mut count = 0u32;
            let rc = PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut size, &mut count, None);
            if rc != PDH_MORE_DATA as u32 && rc != 0 {
                return Err(format!("PdhGetFormattedCounterArray: 0x{rc:08x}"));
            }
            if count == 0 {
                return Ok(HashMap::new());
            }
            // Puffer in u64-Einheiten, damit die Ausrichtung der Strukturen stimmt.
            let mut buf = vec![0u64; (size as usize).div_ceil(8) + 1];
            let items = buf.as_mut_ptr() as *mut PDH_FMT_COUNTERVALUE_ITEM_W;
            let rc = PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &mut size, &mut count, Some(items));
            if rc != 0 {
                return Err(format!("PdhGetFormattedCounterArray: 0x{rc:08x}"));
            }
            let mut map: HashMap<String, i64> = HashMap::new();
            for i in 0..count as usize {
                let item = &*items.add(i);
                let name = item.szName.to_string().unwrap_or_default().to_ascii_lowercase();
                let value = item.FmtValue.Anonymous.largeValue;
                // Instanzen wie luid_…_phys_0, luid_…_phys_1: je LUID aufsummieren.
                let key = match name.find("_phys_") {
                    Some(p) => name[..p].to_string(),
                    None => name,
                };
                *map.entry(key).or_default() += value;
            }
            Ok(map)
        })();
        let _ = PdhCloseQuery(query);
        result
    }
}

pub fn gpus() -> GpuReport {
    gpus_with_luid().0
}

/// Wie [`gpus`], dazu die LUID je Karte (gleiche Reihenfolge).
fn gpus_with_luid() -> (GpuReport, Vec<String>) {
    let adapters = match adapters() {
        Ok(a) => a,
        Err(e) => return (GpuReport { gpus: Vec::new(), note: Some(e) }, Vec::new()),
    };
    let luids: Vec<String> = adapters.iter().map(|a| a.luid.clone()).collect();
    let dedicated = pdh_instances(w!("\\GPU Adapter Memory(*)\\Dedicated Usage"));
    let shared = pdh_instances(w!("\\GPU Adapter Memory(*)\\Shared Usage"));

    let lookup = |r: &Result<HashMap<String, i64>, String>, luid: &str| -> Fact<u64> {
        match r {
            Ok(m) => match m.get(luid) {
                Some(&v) => Fact::known(v.max(0) as u64),
                None => Fact::unknown("kein Leistungsindikator für diese Karte"),
            },
            Err(e) => Fact::unknown(e.clone()),
        }
    };

    let gpus = adapters
        .into_iter()
        .map(|a| Gpu {
            vram_total_bytes: if a.vram_total > 0 {
                Fact::known(a.vram_total)
            } else {
                Fact::unknown("DXGI meldet keinen eigenen Grafikspeicher")
            },
            vram_used_bytes: lookup(&dedicated, &a.luid),
            shared_used_bytes: lookup(&shared, &a.luid),
            name: a.name,
            vendor: a.vendor.to_string(),
            source: "dxgi+pdh".to_string(),
        })
        .collect();
    (GpuReport { gpus, note: None }, luids)
}

pub fn memory() -> Memory {
    let mut st = MEMORYSTATUSEX { dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    match unsafe { GlobalMemoryStatusEx(&mut st) } {
        Ok(()) => Memory { total_bytes: Fact::known(st.ullTotalPhys), available_bytes: Fact::known(st.ullAvailPhys) },
        Err(e) => {
            let note = format!("GlobalMemoryStatusEx: {e}");
            Memory { total_bytes: Fact::unknown(note.clone()), available_bytes: Fact::unknown(note) }
        }
    }
}

// ---------------------------------------------------------------------------
// Laufende Messung: CPU, GPU-Last und Verbrauch je Prozess
// ---------------------------------------------------------------------------

use crate::monitor::{process_role, Cpu, GpuLoad, ProcessUsage, RawLoad};
use windows::core::HSTRING;
use windows::Win32::System::Performance::{PDH_CSTATUS_NEW_DATA, PDH_CSTATUS_VALID_DATA, PDH_FMT, PDH_FMT_DOUBLE};

/// Werte über 100 % nicht abschneiden (Prozess-CPU zählt je Kern).
const PDH_FMT_NOCAP100: u32 = 0x0000_8000;

type Items = Vec<(String, Option<f64>)>;

/// Eine PDH-Abfrage, die über mehrere Messungen offen bleibt. Erst dadurch
/// lassen sich Raten (Prozent Last) berechnen.
struct Query(PDH_HQUERY);

// PDH-Handles dürfen zwischen Threads wandern, solange sie nicht gleichzeitig
// benutzt werden; `LoadSampler::sample` braucht `&mut self`.
unsafe impl Send for Query {}

impl Query {
    fn open() -> Result<Self, String> {
        let mut h = PDH_HQUERY::default();
        let rc = unsafe { PdhOpenQueryW(PCWSTR::null(), 0, &mut h) };
        if rc != 0 {
            return Err(format!("PdhOpenQuery: 0x{rc:08x}"));
        }
        Ok(Self(h))
    }

    fn add(&self, path: &str) -> Result<PDH_HCOUNTER, String> {
        let mut c = PDH_HCOUNTER::default();
        let rc = unsafe { PdhAddEnglishCounterW(self.0, &HSTRING::from(path), 0, &mut c) };
        if rc != 0 {
            return Err(format!("Leistungsindikator {path} nicht verfügbar (0x{rc:08x})"));
        }
        Ok(c)
    }

    fn collect(&self) -> Result<(), String> {
        let rc = unsafe { PdhCollectQueryData(self.0) };
        if rc != 0 {
            return Err(format!("PdhCollectQueryData: 0x{rc:08x}"));
        }
        Ok(())
    }
}

impl Drop for Query {
    fn drop(&mut self) {
        unsafe {
            let _ = PdhCloseQuery(self.0);
        }
    }
}

/// Liest alle Instanzen eines Zählers: Name und Wert, `None`, solange PDH für
/// die Instanz noch keinen gültigen Wert hat (neue Instanz, erste Messung).
/// Die Reihenfolge ist bei Zählern desselben Objekts in einer Abfrage gleich.
fn read(counter: PDH_HCOUNTER, nocap: bool) -> Result<Items, String> {
    let fmt = PDH_FMT(PDH_FMT_DOUBLE.0 | if nocap { PDH_FMT_NOCAP100 } else { 0 });
    unsafe {
        let mut size = 0u32;
        let mut count = 0u32;
        let rc = PdhGetFormattedCounterArrayW(counter, fmt, &mut size, &mut count, None);
        if rc != PDH_MORE_DATA as u32 && rc != 0 {
            return Err(format!("PdhGetFormattedCounterArray: 0x{rc:08x}"));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut buf = vec![0u64; (size as usize).div_ceil(8) + 1];
        let items = buf.as_mut_ptr() as *mut PDH_FMT_COUNTERVALUE_ITEM_W;
        let rc = PdhGetFormattedCounterArrayW(counter, fmt, &mut size, &mut count, Some(items));
        if rc != 0 {
            return Err(format!("PdhGetFormattedCounterArray: 0x{rc:08x}"));
        }
        Ok((0..count as usize)
            .map(|i| {
                let item = &*items.add(i);
                let name = item.szName.to_string().unwrap_or_default();
                let st = item.FmtValue.CStatus;
                let ok = st == PDH_CSTATUS_VALID_DATA || st == PDH_CSTATUS_NEW_DATA;
                (name, ok.then(|| item.FmtValue.Anonymous.doubleValue))
            })
            .collect())
    }
}

/// `pid_1234_luid_0x00000000_0x0000d1b5_phys_0_eng_3_engtype_3d` →
/// (1234, `luid_0x00000000_0x0000d1b5`, `3d`). Speicher-Instanzen haben keinen
/// Engine-Typ, dann ist er leer.
fn parse_gpu_instance(name: &str) -> Option<(u32, String, String)> {
    let n = name.to_ascii_lowercase();
    let pid = n.strip_prefix("pid_")?.split('_').next()?.parse().ok()?;
    let l = n.find("luid_")?;
    let luid = n.get(l..l + 26)?.to_string();
    let engtype = n.find("engtype_").map(|p| n[p + 8..].to_string()).unwrap_or_default();
    Some((pid, luid, engtype))
}

/// Summe je Prozess über alle Instanzen (Karten, Speichersegmente).
fn per_pid_sum(r: &Result<Items, String>) -> HashMap<u32, u64> {
    let mut m = HashMap::new();
    if let Ok(items) = r {
        for (name, v) in items {
            if let (Some((pid, _, _)), Some(v)) = (parse_gpu_instance(name), v) {
                *m.entry(pid).or_default() += v.max(0.0) as u64;
            }
        }
    }
    m
}

/// `chrome#3` → `chrome`.
fn base_name(name: &str) -> &str {
    match name.rfind('#') {
        Some(p) if p + 1 < name.len() && name[p + 1..].chars().all(|c| c.is_ascii_digit()) => &name[..p],
        _ => name,
    }
}

struct Counters {
    cpu: Result<PDH_HCOUNTER, String>,
    proc_cpu: Result<PDH_HCOUNTER, String>,
    proc_id: Result<PDH_HCOUNTER, String>,
    proc_ram: Result<PDH_HCOUNTER, String>,
    gpu_engine: Result<PDH_HCOUNTER, String>,
    gpu_dedicated: Result<PDH_HCOUNTER, String>,
    gpu_shared: Result<PDH_HCOUNTER, String>,
}

pub(crate) struct LoadSampler {
    query: Result<(Query, Counters), String>,
    cores: usize,
}

// Die Zähler-Handles gehören zur Abfrage und wandern mit ihr.
unsafe impl Send for LoadSampler {}

impl LoadSampler {
    pub fn new() -> Self {
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let query = Query::open().map(|q| {
            let c = Counters {
                cpu: q.add("\\Processor(*)\\% Processor Time"),
                proc_cpu: q.add("\\Process(*)\\% Processor Time"),
                proc_id: q.add("\\Process(*)\\ID Process"),
                proc_ram: q.add("\\Process(*)\\Working Set"),
                gpu_engine: q.add("\\GPU Engine(*)\\Utilization Percentage"),
                gpu_dedicated: q.add("\\GPU Process Memory(*)\\Dedicated Usage"),
                gpu_shared: q.add("\\GPU Process Memory(*)\\Shared Usage"),
            };
            // Erste Messung als Bezugspunkt für die Raten.
            let _ = q.collect();
            (q, c)
        });
        Self { query, cores }
    }

    pub fn sample(&mut self) -> RawLoad {
        let mut notes = Vec::new();
        let (report, luids) = gpus_with_luid();
        if let Some(n) = &report.note {
            notes.push(n.clone());
        }
        let (q, c) = match &self.query {
            Ok(x) => x,
            Err(e) => {
                notes.push(e.clone());
                let gpus = report
                    .gpus
                    .into_iter()
                    .map(|gpu| GpuLoad { gpu, utilization_percent: Fact::unknown(e.clone()) })
                    .collect();
                let cpu = Cpu { logical_cores: self.cores, total_percent: Fact::unknown(e.clone()), per_core_percent: Vec::new() };
                return RawLoad { cpu, gpus, processes: Vec::new(), notes };
            }
        };
        if let Err(e) = q.collect() {
            notes.push(e);
        }
        let get = |r: &Result<PDH_HCOUNTER, String>, nocap: bool| r.clone().and_then(|h| read(h, nocap));

        // CPU gesamt und je Kern.
        let cpu = match get(&c.cpu, false) {
            Ok(items) => {
                let mut cores: Vec<(usize, f64)> =
                    items.iter().filter_map(|(n, v)| Some((n.parse().ok()?, v.unwrap_or(0.0)))).collect();
                cores.sort_by_key(|(i, _)| *i);
                let total = items.iter().find(|(n, _)| n.eq_ignore_ascii_case("_total")).and_then(|(_, v)| *v);
                Cpu {
                    logical_cores: self.cores,
                    total_percent: Fact::from_option(total.map(|v| v.clamp(0.0, 100.0)), "noch kein zweiter Messpunkt"),
                    per_core_percent: cores.into_iter().map(|(_, v)| v.clamp(0.0, 100.0)).collect(),
                }
            }
            Err(e) => {
                notes.push(e.clone());
                Cpu { logical_cores: self.cores, total_percent: Fact::unknown(e), per_core_percent: Vec::new() }
            }
        };

        // GPU-Engines: je (Karte, Engine-Typ) und je (Prozess, Engine-Typ)
        // aufsummieren, dann die am stärksten belastete Engine nehmen, wie der
        // Task-Manager.
        let mut by_adapter: HashMap<(String, String), f64> = HashMap::new();
        let mut by_pid_engine: HashMap<(u32, String), f64> = HashMap::new();
        let engines = get(&c.gpu_engine, false);
        match &engines {
            Ok(items) => {
                for (name, v) in items {
                    let (Some((pid, luid, eng)), Some(v)) = (parse_gpu_instance(name), v) else { continue };
                    *by_adapter.entry((luid, eng.clone())).or_default() += v;
                    *by_pid_engine.entry((pid, eng)).or_default() += v;
                }
            }
            Err(e) => notes.push(e.clone()),
        }
        let gpus = report
            .gpus
            .into_iter()
            .enumerate()
            .map(|(i, gpu)| {
                let utilization_percent = match (&engines, luids.get(i)) {
                    (Ok(_), Some(l)) => Fact::known(
                        by_adapter.iter().filter(|((al, _), _)| al == l).map(|(_, v)| *v).fold(0.0f64, f64::max).min(100.0),
                    ),
                    (Err(e), _) => Fact::unknown(e.clone()),
                    (Ok(_), None) => Fact::unknown("Karte ohne LUID"),
                };
                GpuLoad { gpu, utilization_percent }
            })
            .collect();
        let mut gpu_pct: HashMap<u32, f64> = HashMap::new();
        for ((pid, _), v) in &by_pid_engine {
            let e = gpu_pct.entry(*pid).or_default();
            *e = e.max(v.min(100.0));
        }
        let dedicated = get(&c.gpu_dedicated, false);
        let shared = get(&c.gpu_shared, false);
        let vram = per_pid_sum(&dedicated);
        let shm = per_pid_sum(&shared);
        let fact_mem = |r: &Result<Items, String>, m: &HashMap<u32, u64>, pid: u32| match r {
            Ok(_) => Fact::known(m.get(&pid).copied().unwrap_or(0)),
            Err(e) => Fact::unknown(e.clone()),
        };

        // Prozesse: Zähler desselben Objekts haben dieselbe Reihenfolge, die
        // Namen sind aber nicht eindeutig. Darum über die Position verbinden.
        let mut processes = Vec::new();
        match (get(&c.proc_cpu, true), get(&c.proc_id, false)) {
            (Ok(cpu_items), Ok(ids)) if cpu_items.len() == ids.len() => {
                let ram = get(&c.proc_ram, false).ok().filter(|r| r.len() == ids.len());
                for (i, ((name, cpu_v), (_, id))) in cpu_items.iter().zip(&ids).enumerate() {
                    let Some(pid) = id.map(|v| v as u32) else { continue };
                    if pid == 0 || name.eq_ignore_ascii_case("_total") {
                        continue;
                    }
                    let name = base_name(name);
                    processes.push(ProcessUsage {
                        pid,
                        name: name.to_string(),
                        count: 1,
                        role: process_role(name, pid),
                        cpu_percent: Fact::from_option(
                            cpu_v.map(|v| (v / self.cores as f64).clamp(0.0, 100.0)),
                            "noch kein zweiter Messpunkt",
                        ),
                        gpu_percent: match &engines {
                            Ok(_) => Fact::known(gpu_pct.get(&pid).copied().unwrap_or(0.0)),
                            Err(e) => Fact::unknown(e.clone()),
                        },
                        vram_bytes: fact_mem(&dedicated, &vram, pid),
                        shared_bytes: fact_mem(&shared, &shm, pid),
                        ram_bytes: match ram.as_ref().and_then(|r| r[i].1) {
                            Some(v) => Fact::known(v.max(0.0) as u64),
                            None => Fact::unknown("Working Set nicht auslesbar"),
                        },
                    });
                }
            }
            (Err(e), _) | (_, Err(e)) => notes.push(e),
            _ => notes.push("Prozesszähler uneinheitlich, Messung übersprungen".into()),
        }
        RawLoad { cpu, gpus, processes, notes }
    }
}

#[cfg(test)]
mod tests {
    use super::{base_name, parse_gpu_instance};

    #[test]
    fn parses_gpu_instances() {
        assert_eq!(
            parse_gpu_instance("pid_1234_luid_0x00000000_0x0000D1B5_phys_0_eng_3_engtype_Compute"),
            Some((1234, "luid_0x00000000_0x0000d1b5".into(), "compute".into()))
        );
        assert_eq!(
            parse_gpu_instance("pid_7_luid_0x00000000_0x0000d1b5_phys_0"),
            Some((7, "luid_0x00000000_0x0000d1b5".into(), String::new()))
        );
        assert_eq!(parse_gpu_instance("luid_0x00000000_0x0000d1b5_phys_0"), None);
    }

    #[test]
    fn strips_instance_suffix() {
        assert_eq!(base_name("chrome#12"), "chrome");
        assert_eq!(base_name("chrome"), "chrome");
        assert_eq!(base_name("a#b"), "a#b");
    }
}
