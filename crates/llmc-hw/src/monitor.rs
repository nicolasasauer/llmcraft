//! Laufende Messung der Auslastung: CPU, RAM, GPU und wer davon wie viel braucht.
//!
//! Raten wie CPU- oder GPU-Last brauchen zwei Zeitpunkte. Deshalb gibt es einen
//! [`Sampler`] mit Zustand: Er wird einmal angelegt und dann in festen Abständen
//! abgefragt. [`Monitor`] macht das in einem eigenen Thread und hält die letzten
//! Messungen in einem Ringpuffer, z. B. für Graphen in der App.
//!
//! Jede Messung ([`Sample`]) trägt ihren genauen Zeitpunkt und lässt sich als
//! eine JSON-Zeile aufzeichnen und wieder einlesen.

use crate::{Gpu, Memory};
use llmc_core::Fact;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cpu {
    pub logical_cores: usize,
    /// Last über alle Kerne, 0–100 %.
    pub total_percent: Fact<f64>,
    /// Last je logischem Kern, 0–100 %; leer, wenn nicht messbar.
    pub per_core_percent: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuLoad {
    #[serde(flatten)]
    pub gpu: Gpu,
    /// Last der am stärksten belasteten Engine (3D, Compute, Copy …), 0–100 %,
    /// so wie der Task-Manager sie zeigt.
    pub utilization_percent: Fact<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProcessRole {
    /// LLM Craft selbst (App, CLI, MCP-Server, eigene Engine).
    Llmcraft,
    /// Ein anderer Inferenz-Dienst: llama-server, Ollama, LM Studio.
    Inference,
    Other,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessUsage {
    /// Bei mehreren Prozessen gleichen Namens: der mit dem größten Verbrauch.
    pub pid: u32,
    pub name: String,
    /// Wie viele Prozesse dieses Namens zusammengefasst sind.
    #[serde(default = "one")]
    pub count: u32,
    pub role: ProcessRole,
    /// Anteil an der ganzen CPU (alle Kerne zusammen = 100 %).
    pub cpu_percent: Fact<f64>,
    /// Last der am stärksten belasteten GPU-Engine durch diesen Prozess.
    pub gpu_percent: Fact<f64>,
    pub vram_bytes: Fact<u64>,
    /// Grafikspeicher dieses Prozesses, der im System-RAM liegt.
    pub shared_bytes: Fact<u64>,
    /// Arbeitsspeicher im RAM (Working Set bzw. RSS), einschließlich
    /// eingeblendeter Dateien wie Modellgewichte.
    pub ram_bytes: Fact<u64>,
}

fn one() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sample {
    /// Zeitpunkt der Messung in Millisekunden seit 1970 (UTC).
    pub unix_ms: u64,
    pub cpu: Cpu,
    pub memory: Memory,
    pub gpus: Vec<GpuLoad>,
    /// Die Prozesse, die gerade am meisten brauchen, und immer alle
    /// Inferenz-Prozesse; nach Verbrauch absteigend.
    pub processes: Vec<ProcessUsage>,
    /// Gründe, falls eine Quelle nicht funktioniert hat.
    pub note: Option<String>,
}

/// Rohwerte der Plattform, bevor ausgewählt und sortiert wird.
pub(crate) struct RawLoad {
    pub cpu: Cpu,
    pub gpus: Vec<GpuLoad>,
    pub processes: Vec<ProcessUsage>,
    pub notes: Vec<String>,
}

#[cfg(windows)]
use crate::win::LoadSampler;
#[cfg(not(windows))]
use crate::unix::LoadSampler;

/// Misst die Auslastung. Der erste Aufruf von [`Sampler::sample`] nach
/// [`Sampler::new`] vergleicht mit dem Zeitpunkt des Anlegens; Raten sind also
/// erst nach einer kleinen Pause aussagekräftig.
pub struct Sampler {
    inner: LoadSampler,
    top: usize,
}

impl Default for Sampler {
    fn default() -> Self {
        Self::new()
    }
}

impl Sampler {
    pub fn new() -> Self {
        Self { inner: LoadSampler::new(), top: 12 }
    }

    /// Wie viele Prozesse ohne Inferenz-Rolle höchstens gemeldet werden.
    pub fn with_top(mut self, n: usize) -> Self {
        self.top = n;
        self
    }

    pub fn sample(&mut self) -> Sample {
        let raw = self.inner.sample();
        let memory = crate::memory();
        let unix_ms = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0);
        let processes = select_processes(raw.processes, self.top);
        let note = if raw.notes.is_empty() { None } else { Some(raw.notes.join("; ")) };
        Sample { unix_ms, cpu: raw.cpu, memory, gpus: raw.gpus, processes, note }
    }
}

/// Ordnet einen Prozess nach seinem Namen ein (ohne `.exe`, klein).
pub fn process_role(name: &str, pid: u32) -> ProcessRole {
    let n = name.to_ascii_lowercase();
    let n = n.strip_suffix(".exe").unwrap_or(&n);
    if pid == std::process::id() || n.starts_with("llmcraft") {
        return ProcessRole::Llmcraft;
    }
    const INFERENCE: [&str; 6] = ["llama-server", "llama-cli", "ollama", "lm studio", "lmstudio", "llmster"];
    if INFERENCE.iter().any(|p| n.starts_with(p)) || n == "lms" {
        return ProcessRole::Inference;
    }
    ProcessRole::Other
}

/// Grobe Rangfolge für „wer braucht am meisten“: CPU- und GPU-Last in Prozent,
/// dazu 5 Punkte je GiB Grafikspeicher.
fn weight(p: &ProcessUsage) -> f64 {
    let pct = |f: &Fact<f64>| f.get().copied().unwrap_or(0.0);
    let gib = |f: &Fact<u64>| f.get().copied().unwrap_or(0) as f64 / (1u64 << 30) as f64;
    pct(&p.cpu_percent) + pct(&p.gpu_percent) + 5.0 * (gib(&p.vram_bytes) + gib(&p.shared_bytes))
}

/// Summe zweier Werte: bekannt, sobald einer bekannt ist; sonst der erste Grund.
fn add<T: Copy + std::ops::Add<Output = T>>(a: &Fact<T>, b: &Fact<T>) -> Fact<T> {
    match (a.get(), b.get()) {
        (Some(x), Some(y)) => Fact::known(*x + *y),
        (Some(_), None) => a.clone(),
        (None, Some(_)) => b.clone(),
        (None, None) => a.clone(),
    }
}

/// Fasst Prozesse gleichen Namens zusammen (Browser, LM Studio und Ollama
/// starten mehrere), wie der Task-Manager es tut.
fn group_by_name(all: Vec<ProcessUsage>) -> Vec<ProcessUsage> {
    let mut groups: Vec<ProcessUsage> = Vec::new();
    let mut index: std::collections::HashMap<(String, ProcessRole), usize> = std::collections::HashMap::new();
    for p in all {
        let key = (p.name.to_ascii_lowercase(), p.role);
        match index.get(&key) {
            Some(&i) => {
                let g = &mut groups[i];
                if weight(&p) > weight(g) {
                    g.pid = p.pid;
                }
                g.count += p.count;
                g.cpu_percent = add(&g.cpu_percent, &p.cpu_percent).map(|v| v.min(100.0));
                g.gpu_percent = add(&g.gpu_percent, &p.gpu_percent).map(|v| v.min(100.0));
                g.vram_bytes = add(&g.vram_bytes, &p.vram_bytes);
                g.shared_bytes = add(&g.shared_bytes, &p.shared_bytes);
                g.ram_bytes = add(&g.ram_bytes, &p.ram_bytes);
            }
            None => {
                index.insert(key, groups.len());
                groups.push(p);
            }
        }
    }
    groups
}

fn select_processes(all: Vec<ProcessUsage>, top: usize) -> Vec<ProcessUsage> {
    let mut all = group_by_name(all);
    all.sort_by(|a, b| weight(b).total_cmp(&weight(a)));
    let mut others = 0;
    all.retain(|p| {
        if p.role != ProcessRole::Other {
            return true;
        }
        others += 1;
        others <= top && weight(p) > 0.0
    });
    all
}

struct Shared {
    history: Mutex<VecDeque<Sample>>,
    stop: Mutex<bool>,
    wake: Condvar,
    capacity: usize,
    taken: AtomicU64,
}

/// Misst in einem eigenen Thread und hält die letzten Messungen bereit.
/// Beim Fallenlassen hält der Thread an.
pub struct Monitor {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Monitor {
    /// Startet die Messung. `capacity` ist die Zahl der Messungen im
    /// Ringpuffer (z. B. 900 bei einer Sekunde Abstand = 15 Minuten).
    pub fn start(interval: Duration, capacity: usize) -> Self {
        Self::start_with(interval, capacity, |_| {})
    }

    /// Wie [`Monitor::start`]; `on_sample` läuft nach jeder Messung im
    /// Mess-Thread, z. B. um die Oberfläche neu zeichnen zu lassen.
    pub fn start_with(interval: Duration, capacity: usize, on_sample: impl Fn(&Sample) + Send + 'static) -> Self {
        let shared = Arc::new(Shared {
            history: Mutex::new(VecDeque::with_capacity(capacity.min(4096))),
            stop: Mutex::new(false),
            wake: Condvar::new(),
            capacity: capacity.max(1),
            taken: AtomicU64::new(0),
        });
        let s = shared.clone();
        let thread = std::thread::Builder::new()
            .name("llmc-monitor".into())
            .spawn(move || {
                let mut sampler = Sampler::new();
                loop {
                    {
                        let stop = s.stop.lock().unwrap_or_else(|e| e.into_inner());
                        let (stop, _) = s.wake.wait_timeout_while(stop, interval, |st| !*st).unwrap_or_else(|e| e.into_inner());
                        if *stop {
                            return;
                        }
                    }
                    let sample = sampler.sample();
                    on_sample(&sample);
                    let mut h = s.history.lock().unwrap_or_else(|e| e.into_inner());
                    if h.len() == s.capacity {
                        h.pop_front();
                    }
                    h.push_back(sample);
                    s.taken.fetch_add(1, Ordering::Relaxed);
                }
            })
            .expect("Mess-Thread starten");
        Self { shared, thread: Some(thread) }
    }

    pub fn latest(&self) -> Option<Sample> {
        self.shared.history.lock().unwrap_or_else(|e| e.into_inner()).back().cloned()
    }

    /// Wie viele Messungen seit dem Start genommen wurden (auch die, die aus
    /// dem Puffer schon wieder herausgefallen sind).
    pub fn samples_taken(&self) -> u64 {
        self.shared.taken.load(Ordering::Relaxed)
    }

    /// Alle Messungen im Puffer, älteste zuerst.
    pub fn history(&self) -> Vec<Sample> {
        self.shared.history.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect()
    }

    /// Ruft `f` mit dem Puffer auf, ohne ihn zu kopieren.
    pub fn with_history<R>(&self, f: impl FnOnce(&VecDeque<Sample>) -> R) -> R {
        f(&self.shared.history.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

impl Drop for Monitor {
    fn drop(&mut self) {
        *self.shared.stop.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.shared.wake.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Liest eine Aufzeichnung (eine [`Sample`]-Zeile JSON pro Messung). Zeilen,
/// die sich nicht lesen lassen, werden gezählt statt still übergangen.
pub fn read_recording(text: &str) -> (Vec<Sample>, usize) {
    let mut bad = 0;
    let samples = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| match serde_json::from_str::<Sample>(l) {
            Ok(s) => Some(s),
            Err(_) => {
                bad += 1;
                None
            }
        })
        .collect();
    (samples, bad)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn proc(name: &str, cpu: f64) -> ProcessUsage {
        ProcessUsage {
            pid: 42,
            name: name.into(),
            count: 1,
            role: process_role(name, 42),
            cpu_percent: Fact::known(cpu),
            gpu_percent: Fact::known(0.0),
            vram_bytes: Fact::known(0),
            shared_bytes: Fact::known(0),
            ram_bytes: Fact::known(0),
        }
    }

    #[test]
    fn roles() {
        assert_eq!(process_role("llama-server.exe", 1), ProcessRole::Inference);
        assert_eq!(process_role("ollama_llama_server", 1), ProcessRole::Inference);
        assert_eq!(process_role("LM Studio", 1), ProcessRole::Inference);
        assert_eq!(process_role("llmcraft-cli", 1), ProcessRole::Llmcraft);
        assert_eq!(process_role("whatever", std::process::id()), ProcessRole::Llmcraft);
        assert_eq!(process_role("chrome", 1), ProcessRole::Other);
    }

    #[test]
    fn keeps_inference_and_top_others() {
        let all = vec![proc("a", 1.0), proc("b", 30.0), proc("ollama", 0.0), proc("idle", 0.0), proc("c", 5.0)];
        let names: Vec<_> = select_processes(all, 2).into_iter().map(|p| p.name).collect();
        assert_eq!(names, ["b", "c", "ollama"]);
    }

    #[test]
    fn groups_processes_of_the_same_name() {
        let mut a = proc("LM Studio", 2.0);
        a.ram_bytes = Fact::known(100);
        let mut b = proc("lm studio", 3.0);
        b.pid = 7;
        b.ram_bytes = Fact::unknown("weg");
        let g = select_processes(vec![a, b, proc("other", 1.0)], 5);
        assert_eq!(g.len(), 2);
        assert_eq!((g[0].count, g[0].pid), (2, 7));
        assert_eq!(g[0].cpu_percent.get(), Some(&5.0));
        assert_eq!(g[0].ram_bytes.get(), Some(&100));
    }

    #[test]
    fn sample_roundtrips_as_json_line() {
        let mut s = Sampler::new();
        std::thread::sleep(Duration::from_millis(200));
        let sample = s.sample();
        let line = serde_json::to_string(&sample).unwrap();
        let (back, bad) = read_recording(&format!("{line}\n\nkaputt\n{line}\n"));
        assert_eq!((back.len(), bad), (2, 1));
        assert_eq!(back[0].unix_ms, sample.unix_ms);
        assert_eq!(back[0].gpus.len(), sample.gpus.len());
    }

    #[test]
    fn monitor_fills_ring_buffer() {
        // Eine Messung dauert je nach Rechner einige zehn Millisekunden; darum
        // warten, bis der Puffer voll ist und mindestens einmal übergelaufen ist.
        let m = Monitor::start(Duration::from_millis(20), 3);
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while m.samples_taken() < 5 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        let h = m.history();
        assert_eq!(h.len(), 3);
        assert!(h.windows(2).all(|w| w[0].unix_ms <= w[1].unix_ms));
        drop(m);
    }
}
