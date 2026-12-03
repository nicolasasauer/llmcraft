//! Modell-Pool der eigenen Engine: mehrere Modelle gleichzeitig geladen.
//!
//! * Je Modelldatei gibt es eine Spur mit Warteschlange. Anfragen an dasselbe
//!   Modell laufen streng nacheinander (FIFO), Wartende erfahren ihren Platz.
//! * Anfragen an verschiedene Modelle laufen parallel. Die Rechenkerne teilen
//!   sich dann den gemeinsamen Thread-Pool von `llmc-infer` (Rayon), es gibt
//!   also keine Überbelegung; dafür muss eine kurze Frage an Modell B nicht
//!   auf eine lange Antwort von Modell A warten.
//! * Obergrenze nach Anzahl und Speicher. Ist kein Platz, wird das am längsten
//!   unbenutzte Modell entladen, das weder angeheftet ist noch rechnet noch
//!   Wartende hat. Ist alles angeheftet, wird mit Grund abgelehnt; rechnet ein
//!   anderes Modell gerade, wird gewartet.
//! * Jedes Modell hat eine Haltedauer (`keep_alive`). Nach Ablauf ohne
//!   Anfrage wird es entladen ([`Pool::reap`], im Betrieb von einem
//!   Hintergrund-Thread aufgerufen). Angeheftete Modelle laufen nie ab.
//!
//! Der Pool ist über den Modelltyp `M` generisch, damit Tests ohne echte
//! GGUF-Dateien auskommen.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Wie viel gleichzeitig geladen sein darf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Höchstens so viele Modelle (mindestens 1).
    pub max_models: usize,
    /// Höchstens so viele Bytes (Gewichte und KV-Cache), `None` = ohne Grenze.
    pub max_bytes: Option<u64>,
}

/// Ein geladenes Modell mit dem, was es belegt.
pub struct Loaded<M> {
    pub model: M,
    /// Der angefragte Kontext. Das Modell kann weniger hergeben; verglichen
    /// wird mit der Anfrage, sonst lüde jede Folgefrage neu.
    pub requested_ctx: usize,
    /// Der wirkliche Kontext.
    pub context: usize,
    pub bytes: u64,
}

/// Was ein geladenes Modell belegt; bleibt stehen, während es rechnet.
#[derive(Debug, Clone, Copy)]
struct Resident {
    context: usize,
    bytes: u64,
}

struct Lane<M> {
    /// Wartende Anfragen (Tickets), in Ankunftsreihenfolge.
    queue: VecDeque<u64>,
    /// Eine Anfrage hält das Modell gerade.
    busy: bool,
    /// Das Modell, wenn geladen und nicht gerade in Benutzung.
    model: Option<Loaded<M>>,
    /// Belegter Platz: geladen, in Benutzung oder beim Laden reserviert.
    resident: Option<Resident>,
    pinned: bool,
    keep_alive: Duration,
    last_used: Instant,
}

impl<M> Lane<M> {
    fn new(keep_alive: Duration) -> Self {
        Self { queue: VecDeque::new(), busy: false, model: None, resident: None, pinned: false, keep_alive, last_used: Instant::now() }
    }

    /// Darf entladen werden, ohne jemanden zu stören.
    fn idle(&self) -> bool {
        !self.busy && self.queue.is_empty() && self.model.is_some()
    }

    fn unused(&self) -> bool {
        !self.busy && self.queue.is_empty() && self.resident.is_none()
    }

    /// Modell herausnehmen und den Platz freigeben.
    fn evict(&mut self) -> Option<Loaded<M>> {
        self.resident = None;
        self.pinned = false;
        self.model.take()
    }
}

struct State<M> {
    lanes: HashMap<PathBuf, Lane<M>>,
    next_ticket: u64,
}

/// Zustand eines geladenen Modells für die Modellliste.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Info {
    pub context: usize,
    pub bytes: u64,
    pub pinned: bool,
    /// Eine Anfrage rechnet gerade.
    pub busy: bool,
    /// Wartende Anfragen.
    pub queued: usize,
    pub keep_alive: Duration,
    /// Restlaufzeit; `None` bei angehefteten oder gerade benutzten Modellen.
    pub expires_in: Option<Duration>,
}

pub struct Pool<M> {
    state: Mutex<State<M>>,
    cond: Condvar,
    limits: Limits,
    default_keep_alive: Duration,
}

/// Wie oft Wartende nachsehen, ob ihr Auftraggeber noch da ist.
const POLL: Duration = Duration::from_millis(200);

impl<M: Send + 'static> Pool<M> {
    pub fn new(limits: Limits, default_keep_alive: Duration) -> Arc<Self> {
        let limits = Limits { max_models: limits.max_models.max(1), ..limits };
        Arc::new(Self {
            state: Mutex::new(State { lanes: HashMap::new(), next_ticket: 0 }),
            cond: Condvar::new(),
            limits,
            default_keep_alive,
        })
    }

    /// Wie [`Pool::new`], dazu ein Hintergrund-Thread, der abgelaufene Modelle
    /// entlädt. Er endet, sobald der Pool nicht mehr gebraucht wird.
    pub fn with_reaper(limits: Limits, default_keep_alive: Duration) -> Arc<Self> {
        let pool = Self::new(limits, default_keep_alive);
        let weak = Arc::downgrade(&pool);
        let _ = std::thread::Builder::new().name("llmc-keep-alive".into()).spawn(move || loop {
            let Some(pool) = weak.upgrade() else { break };
            let now = Instant::now();
            let next = pool.reap(now);
            drop(pool);
            let wait = next.map_or(Duration::from_secs(1), |t| t.saturating_duration_since(now));
            std::thread::sleep(wait.clamp(Duration::from_millis(20), Duration::from_secs(1)));
        });
        pool
    }

    fn lock(&self) -> MutexGuard<'_, State<M>> {
        // Ein abgestürzter Lauf darf den Pool nicht für immer sperren; die
        // Spur des Abgestürzten räumt [`Lease::drop`] auf.
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Stellt sich in die Warteschlange von `path` und wartet, bis die Anfrage
    /// an der Reihe ist. `wait(platz)` wird beim Warten regelmäßig mit dem
    /// aktuellen Platz (ab 1) aufgerufen; gibt es `false` zurück, wird
    /// abgebrochen.
    pub fn acquire(self: &Arc<Self>, path: &Path, wait: &mut dyn FnMut(usize) -> bool) -> Result<Lease<M>, String> {
        let mut st = self.lock();
        let ticket = st.next_ticket;
        st.next_ticket += 1;
        let keep_alive = self.default_keep_alive;
        st.lanes.entry(path.to_path_buf()).or_insert_with(|| Lane::new(keep_alive)).queue.push_back(ticket);
        loop {
            let lane = st.lanes.get_mut(path).expect("Spur existiert, solange jemand wartet");
            let pos = lane.queue.iter().position(|t| *t == ticket).expect("Ticket steht in der Schlange");
            if pos == 0 && !lane.busy {
                lane.queue.pop_front();
                lane.busy = true;
                let model = lane.model.take();
                drop(st);
                return Ok(Lease { pool: self.clone(), path: path.to_path_buf(), model, keep_alive: None, pin: false });
            }
            // Platz zählt die laufende Anfrage mit: wer allein wartet, ist Nummer 1.
            let place = pos + usize::from(lane.busy);
            let keep_waiting = {
                drop(st);
                let r = wait(place);
                st = self.lock();
                r
            };
            if !keep_waiting {
                let lane = st.lanes.get_mut(path).expect("Spur existiert");
                lane.queue.retain(|t| *t != ticket);
                if lane.unused() {
                    st.lanes.remove(path);
                }
                self.cond.notify_all();
                return Err("abgebrochen, während die Anfrage wartete".into());
            }
            // Ticket noch einmal prüfen, bevor geschlafen wird: zwischen
            // `wait` und neuem Sperren kann die Reihe gekommen sein.
            let lane = st.lanes.get(path).expect("Spur existiert");
            if lane.queue.front() == Some(&ticket) && !lane.busy {
                continue;
            }
            st = self.cond.wait_timeout(st, POLL).unwrap_or_else(|p| p.into_inner()).0;
        }
    }

    /// Schafft Platz für `bytes` und reserviert ihn für `path`. Gibt die
    /// entladenen Modelle zurück (Pfad und Modell; das Modell wird vom
    /// Aufrufer außerhalb der Sperre freigegeben).
    fn make_room(&self, path: &Path, bytes: u64, alive: &dyn Fn() -> bool) -> Result<Vec<(PathBuf, Loaded<M>)>, String> {
        if let Some(max) = self.limits.max_bytes {
            if bytes > max {
                return Err(format!(
                    "das Modell braucht etwa {} und passt nicht in die Speichergrenze von {} (LLMCRAFT_MODEL_MEMORY)",
                    llmc_core::human_bytes(bytes),
                    llmc_core::human_bytes(max)
                ));
            }
        }
        let mut evicted = Vec::new();
        let mut st = self.lock();
        loop {
            let others = || st.lanes.iter().filter(|(p, l)| p.as_path() != path && l.resident.is_some());
            let count = others().count();
            let used: u64 = others().map(|(_, l)| l.resident.map_or(0, |r| r.bytes)).sum();
            let fits_bytes = self.limits.max_bytes.is_none_or(|max| used + bytes <= max);
            if count < self.limits.max_models && fits_bytes {
                st.lanes.get_mut(path).expect("Spur der eigenen Anfrage").resident = Some(Resident { context: 0, bytes });
                return Ok(evicted);
            }
            // Am längsten unbenutztes, freies, nicht angeheftetes Modell.
            let victim = st
                .lanes
                .iter()
                .filter(|(p, l)| p.as_path() != path && l.idle() && !l.pinned)
                .min_by_key(|(_, l)| l.last_used)
                .map(|(p, _)| p.clone());
            if let Some(v) = victim {
                let lane = st.lanes.get_mut(&v).expect("eben gefunden");
                if let Some(m) = lane.evict() {
                    evicted.push((v.clone(), m));
                }
                if lane.unused() {
                    st.lanes.remove(&v);
                }
                self.cond.notify_all();
                continue;
            }
            // Wird bald etwas frei (ein anderes Modell rechnet oder hat Wartende)?
            let waitable = st.lanes.iter().any(|(p, l)| p.as_path() != path && l.resident.is_some() && !l.pinned);
            if !waitable {
                let pinned = st.lanes.values().filter(|l| l.pinned).count();
                return Err(format!(
                    "kein Platz für ein weiteres Modell: {pinned} angeheftet (Grenze {} Modelle{}); \
                     eines mit models.unpin lösen oder mit models.unload entladen",
                    self.limits.max_models,
                    self.limits.max_bytes.map(|b| format!(", {}", llmc_core::human_bytes(b))).unwrap_or_default()
                ));
            }
            if !alive() {
                return Err("abgebrochen, während auf freien Speicher gewartet wurde".into());
            }
            st = self.cond.wait_timeout(st, POLL).unwrap_or_else(|p| p.into_inner()).0;
        }
    }

    /// Entlädt abgelaufene Modelle. Gibt den nächsten Ablaufzeitpunkt zurück.
    pub fn reap(&self, now: Instant) -> Option<Instant> {
        let mut freed = Vec::new();
        let mut next: Option<Instant> = None;
        {
            let mut st = self.lock();
            let mut empty = Vec::new();
            for (p, lane) in st.lanes.iter_mut() {
                if !lane.idle() || lane.pinned {
                    continue;
                }
                let deadline = lane.last_used + lane.keep_alive;
                if deadline <= now {
                    freed.extend(lane.evict());
                    if lane.unused() {
                        empty.push(p.clone());
                    }
                } else {
                    next = Some(next.map_or(deadline, |n| n.min(deadline)));
                }
            }
            for p in empty {
                st.lanes.remove(&p);
            }
            if !freed.is_empty() {
                self.cond.notify_all();
            }
        }
        drop(freed);
        next
    }

    /// Entlädt `path`. `Ok(false)`, wenn es nicht geladen war.
    pub fn unload(&self, path: &Path) -> Result<bool, String> {
        let freed = {
            let mut st = self.lock();
            let Some(lane) = st.lanes.get_mut(path) else { return Ok(false) };
            if lane.busy || !lane.queue.is_empty() {
                return Err(format!(
                    "das Modell rechnet gerade ({} warten); nach der Antwort erneut versuchen",
                    lane.queue.len()
                ));
            }
            let freed = lane.evict();
            st.lanes.remove(path);
            self.cond.notify_all();
            freed
        };
        Ok(freed.is_some())
    }

    /// Heftet ein geladenes Modell an oder löst es.
    pub fn set_pinned(&self, path: &Path, pinned: bool) -> Result<(), String> {
        let mut st = self.lock();
        match st.lanes.get_mut(path) {
            Some(lane) if lane.resident.is_some() => {
                lane.pinned = pinned;
                if !pinned {
                    // Die Haltedauer beginnt mit dem Lösen neu.
                    lane.last_used = Instant::now();
                }
                self.cond.notify_all();
                Ok(())
            }
            _ => Err("das Modell ist nicht geladen; erst mit models.load laden (dort geht auch pin: true)".into()),
        }
    }

    /// Alle geladenen Modelle.
    pub fn snapshot(&self, now: Instant) -> HashMap<PathBuf, Info> {
        let st = self.lock();
        st.lanes
            .iter()
            .filter_map(|(p, l)| {
                let r = l.resident?;
                let expires_in =
                    (l.idle() && !l.pinned).then(|| (l.last_used + l.keep_alive).saturating_duration_since(now));
                Some((
                    p.clone(),
                    Info {
                        context: r.context,
                        bytes: r.bytes,
                        pinned: l.pinned,
                        busy: l.busy,
                        queued: l.queue.len(),
                        keep_alive: l.keep_alive,
                        expires_in,
                    },
                ))
            })
            .collect()
    }

    /// Entlädt alle Modelle, sobald keines mehr rechnet. `stop()` wird
    /// währenddessen gesetzt erwartet, damit laufende Antworten enden.
    pub fn clear_when_idle(&self) {
        let mut freed = Vec::new();
        let mut st = self.lock();
        while st.lanes.values().any(|l| l.busy) {
            st = self.cond.wait_timeout(st, POLL).unwrap_or_else(|p| p.into_inner()).0;
        }
        for lane in st.lanes.values_mut() {
            freed.extend(lane.evict());
        }
        st.lanes.retain(|_, l| !l.queue.is_empty());
        self.cond.notify_all();
        drop(st);
        drop(freed);
    }
}

/// Das Recht, ein Modell zu benutzen, bis die Anfrage fertig ist. Beim
/// Fallenlassen kommt das Modell zurück in den Pool und die nächste
/// Anfrage ist dran.
pub struct Lease<M: Send + 'static> {
    pool: Arc<Pool<M>>,
    path: PathBuf,
    model: Option<Loaded<M>>,
    keep_alive: Option<Duration>,
    pin: bool,
}

impl<M: Send + 'static> Lease<M> {
    /// Haltedauer ab Ende dieser Anfrage. Ohne Aufruf bleibt die bisherige.
    pub fn set_keep_alive(&mut self, keep_alive: Duration) {
        self.keep_alive = Some(keep_alive);
    }

    /// Heftet das Modell am Ende dieser Anfrage an.
    pub fn pin(&mut self) {
        self.pin = true;
    }

    pub fn model(&mut self) -> Option<&mut Loaded<M>> {
        self.model.as_mut()
    }

    /// Sorgt dafür, dass das Modell mit diesem Kontext geladen ist. Lädt bei
    /// Bedarf mit `load` (außerhalb der Pool-Sperre) und entlädt vorher
    /// andere, wenn kein Platz ist; für jedes entladene wird `evicted`
    /// aufgerufen. Gibt `true` zurück, wenn neu geladen wurde.
    ///
    /// `load` bekommt nichts und liefert Modell, wirklichen Kontext und
    /// belegte Bytes. `estimate` ist der vorab reservierte Platz.
    pub fn ensure(
        &mut self,
        requested_ctx: usize,
        estimate: u64,
        evicted: &mut dyn FnMut(&Path),
        alive: &dyn Fn() -> bool,
        load: impl FnOnce() -> Result<(M, usize, u64), String>,
    ) -> Result<bool, String> {
        if self.model.as_ref().is_some_and(|m| m.requested_ctx == requested_ctx) {
            return Ok(false);
        }
        // Altes Modell (anderer Kontext) zuerst freigeben.
        self.model = None;
        self.pool.lock().lanes.get_mut(&self.path).expect("eigene Spur").resident = None;
        let freed = self.pool.make_room(&self.path, estimate, alive)?;
        for (p, m) in freed {
            drop(m);
            evicted(&p);
        }
        match load() {
            Ok((model, context, bytes)) => {
                let mut st = self.pool.lock();
                st.lanes.get_mut(&self.path).expect("eigene Spur").resident = Some(Resident { context, bytes });
                drop(st);
                self.model = Some(Loaded { model, requested_ctx, context, bytes });
                Ok(true)
            }
            Err(e) => {
                self.pool.lock().lanes.get_mut(&self.path).expect("eigene Spur").resident = None;
                self.pool.cond.notify_all();
                Err(e)
            }
        }
    }
}

impl<M: Send + 'static> Drop for Lease<M> {
    fn drop(&mut self) {
        let mut model = self.model.take();
        // Ist die Rechnung abgestürzt, ist das Modell in unklarem Zustand:
        // verwerfen, damit die nächste Anfrage sauber neu lädt.
        if std::thread::panicking() {
            model = None;
        }
        let mut freed = None;
        {
            let mut st = self.pool.lock();
            if let Some(lane) = st.lanes.get_mut(&self.path) {
                lane.busy = false;
                lane.last_used = Instant::now();
                if let Some(k) = self.keep_alive {
                    lane.keep_alive = k;
                }
                match model {
                    Some(m) => {
                        lane.resident = Some(Resident { context: m.context, bytes: m.bytes });
                        if self.pin {
                            lane.pinned = true;
                        }
                        lane.model = Some(m);
                        // Haltedauer 0: gleich entladen, außer es wartet schon jemand.
                        if lane.keep_alive.is_zero() && !lane.pinned && lane.queue.is_empty() {
                            freed = lane.evict();
                        }
                    }
                    None => {
                        lane.resident = None;
                        lane.pinned = false;
                    }
                }
                if lane.unused() {
                    st.lanes.remove(&self.path);
                }
            }
            self.pool.cond.notify_all();
        }
        drop(freed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Testmodell: zählt, wie viele gerade im Speicher sind.
    struct Dummy(Arc<AtomicUsize>);

    impl Drop for Dummy {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn pool(max_models: usize, max_bytes: Option<u64>) -> (Arc<Pool<Dummy>>, Arc<AtomicUsize>) {
        (Pool::new(Limits { max_models, max_bytes }, Duration::from_secs(300)), Arc::new(AtomicUsize::new(0)))
    }

    /// Lädt `name` (falls nötig) und gibt das Modell gleich wieder frei.
    fn use_model(pool: &Arc<Pool<Dummy>>, live: &Arc<AtomicUsize>, name: &str, bytes: u64) -> Result<Vec<PathBuf>, String> {
        let mut lease = pool.acquire(Path::new(name), &mut |_| true)?;
        let mut evicted = Vec::new();
        let live = live.clone();
        lease.ensure(512, bytes, &mut |p| evicted.push(p.to_path_buf()), &|| true, move || {
            live.fetch_add(1, Ordering::SeqCst);
            Ok((Dummy(live), 512, bytes))
        })?;
        Ok(evicted)
    }

    fn loaded(pool: &Arc<Pool<Dummy>>) -> Vec<String> {
        let mut v: Vec<String> = pool.snapshot(Instant::now()).keys().map(|p| p.display().to_string()).collect();
        v.sort();
        v
    }

    #[test]
    fn evicts_the_least_recently_used_model() {
        let (pool, live) = pool(2, None);
        use_model(&pool, &live, "a", 1).unwrap();
        use_model(&pool, &live, "b", 1).unwrap();
        use_model(&pool, &live, "a", 1).unwrap(); // a ist jetzt jünger als b
        let evicted = use_model(&pool, &live, "c", 1).unwrap();
        assert_eq!(evicted, vec![PathBuf::from("b")]);
        assert_eq!(loaded(&pool), ["a", "c"]);
        assert_eq!(live.load(Ordering::SeqCst), 2, "das verdrängte Modell ist freigegeben");
    }

    #[test]
    fn evicts_by_memory_and_rejects_oversized_models() {
        let (pool, live) = pool(8, Some(100));
        use_model(&pool, &live, "a", 60).unwrap();
        use_model(&pool, &live, "b", 30).unwrap();
        let evicted = use_model(&pool, &live, "c", 50).unwrap();
        assert_eq!(evicted, vec![PathBuf::from("a")]);
        let e = use_model(&pool, &live, "riesig", 101).unwrap_err();
        assert!(e.contains("Speichergrenze"), "{e}");
    }

    #[test]
    fn pinned_models_are_never_evicted() {
        let (pool, live) = pool(2, None);
        use_model(&pool, &live, "a", 1).unwrap();
        use_model(&pool, &live, "b", 1).unwrap();
        pool.set_pinned(Path::new("a"), true).unwrap();
        // a ist älter, aber angeheftet: b muss gehen.
        assert_eq!(use_model(&pool, &live, "c", 1).unwrap(), vec![PathBuf::from("b")]);
        pool.set_pinned(Path::new("c"), true).unwrap();
        let e = use_model(&pool, &live, "d", 1).unwrap_err();
        assert!(e.contains("angeheftet"), "{e}");
        assert_eq!(loaded(&pool), ["a", "c"]);
        // Nicht geladene Modelle lassen sich nicht anheften.
        assert!(pool.set_pinned(Path::new("d"), true).is_err());
        pool.set_pinned(Path::new("a"), false).unwrap();
        assert_eq!(use_model(&pool, &live, "d", 1).unwrap(), vec![PathBuf::from("a")]);
    }

    #[test]
    fn keep_alive_expires_unless_pinned() {
        let (pool, live) = pool(4, None);
        let mut lease = pool.acquire(Path::new("kurz"), &mut |_| true).unwrap();
        let l = live.clone();
        lease.ensure(512, 1, &mut |_| {}, &|| true, move || {
            l.fetch_add(1, Ordering::SeqCst);
            Ok((Dummy(l), 512, 1))
        })
        .unwrap();
        lease.set_keep_alive(Duration::from_secs(10));
        drop(lease);
        use_model(&pool, &live, "fest", 1).unwrap();
        pool.set_pinned(Path::new("fest"), true).unwrap();
        use_model(&pool, &live, "normal", 1).unwrap(); // Vorgabe: 300 s

        let now = Instant::now();
        let info = pool.snapshot(now);
        assert!(info[Path::new("kurz")].expires_in.unwrap() <= Duration::from_secs(10));
        assert_eq!(info[Path::new("fest")].expires_in, None, "angeheftet läuft nicht ab");

        // Nach 11 s ist nur das kurze Modell weg …
        let next = pool.reap(now + Duration::from_secs(11));
        assert_eq!(loaded(&pool), ["fest", "normal"]);
        assert!(next.is_some(), "das normale Modell läuft noch ab");
        // … nach einer Stunde auch das normale, das angeheftete bleibt.
        assert_eq!(pool.reap(now + Duration::from_secs(3600)), None);
        assert_eq!(loaded(&pool), ["fest"]);
        assert_eq!(live.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn keep_alive_zero_unloads_right_after_the_answer() {
        let (pool, live) = pool(4, None);
        let mut lease = pool.acquire(Path::new("a"), &mut |_| true).unwrap();
        let l = live.clone();
        lease.ensure(512, 1, &mut |_| {}, &|| true, move || {
            l.fetch_add(1, Ordering::SeqCst);
            Ok((Dummy(l), 512, 1))
        })
        .unwrap();
        lease.set_keep_alive(Duration::ZERO);
        assert_eq!(loaded(&pool), ["a"], "während der Antwort geladen");
        drop(lease);
        assert!(loaded(&pool).is_empty());
        assert_eq!(live.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn queue_runs_requests_in_arrival_order_and_reports_places() {
        let (pool, _live) = pool(4, None);
        let first = pool.acquire(Path::new("m"), &mut |_| true).unwrap();
        let order = Arc::new(Mutex::new(Vec::new()));
        let places = Arc::new(Mutex::new(Vec::new()));
        let mut handles = Vec::new();
        for i in 0..3 {
            let (p, order, places) = (pool.clone(), order.clone(), places.clone());
            handles.push(std::thread::spawn(move || {
                let mut seen = None;
                let lease = p
                    .acquire(Path::new("m"), &mut |p| {
                        if seen.is_none() {
                            seen = Some(p);
                            places.lock().unwrap().push((i, p));
                        }
                        true
                    })
                    .unwrap();
                order.lock().unwrap().push(i);
                std::thread::sleep(Duration::from_millis(20));
                drop(lease);
            }));
            // Erst weiter, wenn diese Anfrage in der Schlange steht.
            while pool.lock().lanes[Path::new("m")].queue.len() < i + 1 {
                std::thread::yield_now();
            }
        }
        // Ein anderes Modell ist nicht blockiert.
        drop(pool.acquire(Path::new("anderes"), &mut |_| panic!("darf nicht warten")).unwrap());
        drop(first);
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(*order.lock().unwrap(), vec![0, 1, 2]);
        let mut places = places.lock().unwrap().clone();
        places.sort();
        assert_eq!(places, vec![(0, 1), (1, 2), (2, 3)]);
    }

    #[test]
    fn waiting_request_can_give_up() {
        let (pool, _live) = pool(4, None);
        let first = pool.acquire(Path::new("m"), &mut |_| true).unwrap();
        let e = pool.acquire(Path::new("m"), &mut |_| false).err().unwrap();
        assert!(e.contains("abgebrochen"));
        assert!(pool.lock().lanes[Path::new("m")].queue.is_empty());
        drop(first);
        assert!(pool.lock().lanes.is_empty(), "Spur aufgeräumt");
    }

    #[test]
    fn busy_models_are_not_unloaded_or_evicted() {
        let (pool, live) = pool(1, None);
        use_model(&pool, &live, "a", 1).unwrap();
        let busy = pool.acquire(Path::new("a"), &mut |_| true).unwrap();
        assert!(pool.unload(Path::new("a")).is_err());
        // Ein zweites Modell wartet, bis a fertig ist, und verdrängt es dann.
        let (p2, l2) = (pool.clone(), live.clone());
        let h = std::thread::spawn(move || use_model(&p2, &l2, "b", 1));
        std::thread::sleep(Duration::from_millis(50));
        assert!(!h.is_finished(), "wartet auf freien Platz");
        drop(busy);
        assert_eq!(h.join().unwrap().unwrap(), vec![PathBuf::from("a")]);
        assert!(pool.unload(Path::new("b")).unwrap());
        assert!(!pool.unload(Path::new("b")).unwrap());
    }
}
