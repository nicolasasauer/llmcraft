//! GPU und RAM unter Windows, ohne Fremdwerkzeug.
//!
//! DXGI liefert Name, Hersteller, Gesamt-VRAM und die Adapter-LUID. Die
//! Leistungsindikatoren (PDH) liefern die aktuelle Belegung je LUID, dieselben
//! Zahlen, die der Task-Manager zeigt. Erst die LUID macht die Zuordnung sicher.

// Eines der Module, in denen `unsafe` erlaubt ist (siehe AGENTS.md).
#![allow(unsafe_code)]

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
    // SAFETY: CreateDXGIFactory1 hat keine Vorbedingungen; das Ergebnis ist ein gezähltes COM-Objekt.
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.map_err(|e| format!("DXGI: {e}"))?;
    let mut out = Vec::new();
    for i in 0.. {
        // SAFETY: `factory` ist ein gültiges COM-Objekt; ein Index hinter dem letzten Adapter liefert einen Fehler.
        let adapter = match unsafe { factory.EnumAdapters1(i) } {
            Ok(a) => a,
            Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(e) => return Err(format!("DXGI EnumAdapters1: {e}")),
        };
        // SAFETY: `adapter` ist gültig; GetDesc1 füllt eine eigene Struktur.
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
    // SAFETY: Alle PDH-Aufrufe bekommen Zeiger auf lokale Werte, die den Aufruf überleben. Der Puffer
    // hat die Größe, die PDH selbst verlangt hat, und wird nur für die gemeldete Zahl von Einträgen
    // gelesen. Die Abfrage wird auf jedem Weg wieder geschlossen.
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
    let adapters = match adapters() {
        Ok(a) => a,
        Err(e) => return GpuReport { gpus: Vec::new(), note: Some(e) },
    };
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
    GpuReport { gpus, note: None }
}

pub fn memory() -> Memory {
    let mut st = MEMORYSTATUSEX { dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: `st` ist eine gültige Struktur mit gesetzter Länge.
    match unsafe { GlobalMemoryStatusEx(&mut st) } {
        Ok(()) => Memory { total_bytes: Fact::known(st.ullTotalPhys), available_bytes: Fact::known(st.ullAvailPhys) },
        Err(e) => {
            let note = format!("GlobalMemoryStatusEx: {e}");
            Memory { total_bytes: Fact::unknown(note.clone()), available_bytes: Fact::unknown(note) }
        }
    }
}
