//! `bench.run`: Performance-Bench eines Modells über mehrere Kontextlängen.
//!
//! Gemessen wird über die [`llmc_engine::Engine`], also für jedes Backend
//! gleich: Prompt-Verarbeitung und Generierung in Tokens/s sowie die Zeit bis
//! zum ersten Token, je Kontextlänge mit mehreren Wiederholungen (Median und
//! Streuung).
//!
//! Ablauf je Kontextlänge:
//! 1. Ein kurzer Aufwärmlauf lädt das Modell mit dieser Kontextlänge und misst,
//!    wie viele Tokens ein Wort des Füllprompts ungefähr ergibt. Er zählt nicht.
//! 2. Danach `reps` Läufe mit einem Prompt, der den Kontext zu gut zwei Dritteln
//!    füllt und Platz für `gen` erzeugte Tokens lässt.
//!
//! Damit kein Prompt aus dem KV-Cache kommt, beginnt jeder Prompt mit einer
//! eigenen Kennung und eigenen Zufallswörtern. Die eigene Engine nutzt nur den
//! gemeinsamen Token-Anfang zweier Prompts weiter (siehe `llmc-engine`,
//! `native.rs`); übrig bleibt der Anfang der Chat-Vorlage, wenige Tokens.
//! llama.cpp und Ollama arbeiten mit demselben Präfix-Prinzip.
//!
//! Was ein Backend nicht meldet, bleibt ein [`Fact`] mit Grund.

use crate::{command, schema, CmdError, Ctx, Effect, Progress};
use futures_util::StreamExt;
use llmc_core::{ChatMessage, ChatRequest, Certainty, Event, Fact, GpuMode, LoadOptions, Role, Sampling};
use llmc_engine::{ModelEntry, ModelState};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::Instant;

/// Platz, den ein Prompt neben den erzeugten Tokens mindestens braucht.
pub const MIN_PROMPT_ROOM: u32 = 128;
/// Höchste erlaubte Kontextlänge (wie bei `chat.send`).
pub const MAX_CONTEXT: u32 = 1_048_576;
pub const MAX_GEN: u32 = 8192;
pub const MAX_REPS: u32 = 100;
pub const MAX_CONTEXTS: usize = 16;

/// Wörter des Aufwärmlaufs, an dem die Tokens je Wort gemessen werden
/// (höchstens; bei kleinem Kontext weniger, siehe [`calibration_words`]).
const CALIBRATION_WORDS: usize = 300;
/// Erzeugte Tokens im Aufwärmlauf.
const WARMUP_GEN: u32 = 8;
/// Anteil des freien Kontexts, den der Prompt füllen soll. Der Rest ist
/// Sicherheitsabstand, weil die Tokenzahl je Wort nur gemessen, nicht exakt ist.
const FILL: f64 = 0.8;
/// Tokens je Wort, wenn das Backend die Prompt-Länge nicht meldet. Bewusst
/// hoch angesetzt, damit der Prompt sicher in den Kontext passt.
const FALLBACK_TOKENS_PER_WORD: f64 = 2.5;

fn default_gen() -> u32 {
    128
}
fn default_reps() -> u32 {
    3
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchArgs {
    /// `backend/id` oder ein eindeutiger Name.
    pub model: String,
    /// Kontextlängen in Tokens, je eine Messreihe.
    pub contexts: Vec<u32>,
    /// Zu erzeugende Tokens je Lauf.
    #[serde(default = "default_gen")]
    pub gen: u32,
    /// Wiederholungen je Kontextlänge.
    #[serde(default = "default_reps")]
    pub reps: u32,
    #[serde(default)]
    pub gpu: GpuMode,
}

/// Median und Streuung einer Messreihe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stat {
    /// Anzahl der Läufe mit Wert.
    pub n: usize,
    pub median: f64,
    pub min: f64,
    pub max: f64,
    /// Stichproben-Standardabweichung; `None` bei nur einem Wert.
    pub stddev: Option<f64>,
}

impl Stat {
    /// `None` bei leerer Eingabe. Nicht endliche Werte werden ignoriert.
    pub fn of(values: &[f64]) -> Option<Stat> {
        let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            return None;
        }
        v.sort_by(|a, b| a.total_cmp(b));
        let n = v.len();
        let median = if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 };
        let stddev = (n > 1).then(|| {
            let mean = v.iter().sum::<f64>() / n as f64;
            (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt()
        });
        Some(Stat { n, median, min: v[0], max: v[n - 1], stddev })
    }

    /// Streuung relativ zum Median in Prozent, falls bestimmbar.
    pub fn spread_percent(&self) -> Option<f64> {
        let sd = self.stddev?;
        (self.median != 0.0).then(|| sd / self.median.abs() * 100.0)
    }
}

/// Fasst die Werte mehrerer Läufe zusammen. Fehlt ein Wert in allen Läufen,
/// bleibt das Ergebnis unbekannt mit dem Grund des Backends; fehlt er nur in
/// manchen, steht das als Hinweis dabei.
pub fn summarize(facts: &[Fact<f64>]) -> Fact<Stat> {
    let known: Vec<f64> = facts.iter().filter_map(|f| f.get().copied()).collect();
    let missing: Vec<&Fact<f64>> = facts.iter().filter(|f| !f.is_known()).collect();
    match Stat::of(&known) {
        None => {
            let first = missing.first();
            Fact {
                value: None,
                certainty: first.map(|f| f.certainty).unwrap_or(Certainty::Unknown),
                note: Some(first.and_then(|f| f.note.clone()).unwrap_or_else(|| "keine Läufe".into())),
            }
        }
        Some(stat) if missing.is_empty() => Fact::known(stat),
        Some(stat) => {
            let why = missing[0].note.as_deref().unwrap_or("ohne Grund");
            Fact::known_with_note(stat, format!("{} von {} Läufen ohne Wert: {why}", missing.len(), facts.len()))
        }
    }
}

/// Ein einzelner gemessener Lauf.
#[derive(Debug, Clone, Serialize)]
pub struct BenchRun {
    pub prompt_tokens: Fact<u64>,
    pub completion_tokens: Fact<u64>,
    pub prompt_tokens_per_second: Fact<f64>,
    pub tokens_per_second: Fact<f64>,
    pub time_to_first_token_ms: Fact<f64>,
    pub stop_reason: Fact<String>,
}

/// Messreihe für eine Kontextlänge.
#[derive(Debug, Clone, Serialize)]
pub struct BenchPoint {
    pub context: u32,
    /// Prompt-Länge, die tatsächlich gerechnet wurde.
    pub prompt_tokens: Fact<Stat>,
    pub completion_tokens: Fact<Stat>,
    pub prompt_tokens_per_second: Fact<Stat>,
    pub tokens_per_second: Fact<Stat>,
    pub time_to_first_token_ms: Fact<Stat>,
    pub runs: Vec<BenchRun>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchReport {
    /// Aufgelöster Name, `backend/id`.
    pub model: String,
    pub backend: String,
    pub gen: u32,
    pub reps: u32,
    pub points: Vec<BenchPoint>,
    /// Wie gemessen wurde und was dabei auffiel.
    pub notes: Vec<String>,
}

/// Prüft die Parameter, bevor ein Modell gesucht oder geladen wird.
pub fn check_args(args: &BenchArgs) -> Result<(), CmdError> {
    if args.contexts.is_empty() {
        return Err(CmdError::invalid("mindestens eine Kontextlänge angeben, z. B. 2048,8192"));
    }
    if args.contexts.len() > MAX_CONTEXTS {
        return Err(CmdError::invalid(format!("höchstens {MAX_CONTEXTS} Kontextlängen auf einmal")));
    }
    if args.gen == 0 {
        return Err(CmdError::invalid("gen muss mindestens 1 sein: ohne erzeugte Tokens gibt es kein Generierungstempo"));
    }
    if args.gen > MAX_GEN {
        return Err(CmdError::invalid(format!("gen darf höchstens {MAX_GEN} sein")));
    }
    if args.reps == 0 {
        return Err(CmdError::invalid("reps muss mindestens 1 sein"));
    }
    if args.reps > MAX_REPS {
        return Err(CmdError::invalid(format!("reps darf höchstens {MAX_REPS} sein")));
    }
    for (i, &c) in args.contexts.iter().enumerate() {
        if c == 0 {
            return Err(CmdError::invalid("Kontextlänge 0 ist nicht möglich"));
        }
        if c > MAX_CONTEXT {
            return Err(CmdError::invalid(format!("Kontextlänge {c} ist größer als die erlaubten {MAX_CONTEXT}")));
        }
        let need = args.gen + MIN_PROMPT_ROOM;
        if c < need {
            return Err(CmdError::invalid(format!(
                "Kontextlänge {c} lässt neben {} erzeugten Tokens keinen Platz für einen Prompt; mindestens {need} angeben oder gen verkleinern",
                args.gen
            )));
        }
        if args.contexts[..i].contains(&c) {
            return Err(CmdError::invalid(format!("Kontextlänge {c} steht doppelt in der Liste")));
        }
    }
    Ok(())
}

/// Lehnt Kontextlängen über der Trainingslänge des Modells ab. Bei geladenen
/// Modellen melden die Backends die aktuelle, nicht die größte Länge; dann
/// lässt sich nichts prüfen und das steht in den Hinweisen.
pub fn check_model_context(contexts: &[u32], model: &ModelEntry) -> Result<Option<String>, CmdError> {
    if model.state == ModelState::Loaded {
        return Ok(Some("Modell war schon geladen: die größte Kontextlänge ließ sich vorab nicht prüfen".into()));
    }
    match model.context_length.get() {
        Some(&max) => {
            if let Some(&c) = contexts.iter().find(|&&c| c as u64 > max) {
                return Err(CmdError::invalid(format!(
                    "Kontextlänge {c} ist größer als die {max} Tokens, für die {} gebaut ist",
                    model.full_name()
                )));
            }
            Ok(None)
        }
        None => Ok(Some(format!(
            "größte Kontextlänge des Modells unbekannt ({}), nicht vorab geprüft",
            model.context_length.note.as_deref().unwrap_or("ohne Grund")
        ))),
    }
}

/// Kleiner, reproduzierbarer Zufallsgenerator (SplitMix64); für Füllwörter genügt das.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

const WORDS: &[&str] = &[
    "Haus", "Baum", "Fluss", "Stadt", "Licht", "Stein", "Wolke", "Brücke", "Garten", "Fenster", "Straße", "Berg",
    "Wald", "Feld", "Insel", "Hafen", "Turm", "Markt", "Schule", "Zug", "Uhr", "Buch", "Lampe", "Tisch", "Stuhl",
    "Tür", "Dach", "Weg", "Meer", "Sonne", "Mond", "Stern", "Regen", "Schnee", "Wind", "Feuer", "Wasser", "Erde",
    "rot", "blau", "grün", "alt", "neu", "klein", "groß", "hell", "dunkel", "leise", "schnell", "langsam", "warm",
    "kalt", "weit", "nah", "geht", "kommt", "sieht", "hört", "baut", "liest", "schreibt", "trägt", "findet", "sucht",
    "river", "garden", "window", "silver", "market", "harbor", "engine", "signal", "pencil", "candle", "ladder",
];

/// Ein Prompt mit `words` Füllwörtern, der sich ab dem ersten Inhaltszeichen
/// von jedem anderen Lauf unterscheidet (Kennung plus eigene Zufallswörter).
pub fn bench_prompt(seed: u64, words: usize) -> String {
    let mut rng = Rng(seed);
    let mut s = format!("Lauf {:016x}:", rng.next());
    for _ in 0..words {
        s.push(' ');
        s.push_str(WORDS[(rng.next() % WORDS.len() as u64) as usize]);
    }
    s.push_str("\n\nErzähle nun ausführlich eine lange Geschichte, in der möglichst viele dieser Wörter vorkommen.");
    s
}

/// Wie viele Füllwörter in einen Kontext passen, gemessen an `tokens_per_word`.
pub fn words_for(context: u32, gen: u32, tokens_per_word: f64) -> usize {
    let room = (context - gen) as f64 * FILL;
    ((room / tokens_per_word.max(0.5)).floor() as usize).max(1)
}

/// Füllwörter des Aufwärmlaufs: so viele, dass sie auch bei vorsichtig
/// geschätzten Tokens je Wort sicher in den Kontext passen.
pub fn calibration_words(context: u32) -> usize {
    words_for(context, WARMUP_GEN, FALLBACK_TOKENS_PER_WORD).min(CALIBRATION_WORDS)
}

/// Startwert für die Füllwörter: Uhrzeit, damit auch ein zweiter Aufruf im
/// selben Prozess (MCP) nicht auf einen schon gerechneten Prompt trifft.
fn base_seed() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x5EED)
}

async fn one_run(ctx: &Ctx, model: &ModelEntry, context: u32, gpu: GpuMode, prompt: String, gen: u32, seed: u64) -> Result<BenchRun, CmdError> {
    let req = ChatRequest {
        model: model.id.clone(),
        messages: vec![ChatMessage::new(Role::User, prompt)],
        sampling: Sampling { temperature: Some(0.7), max_tokens: Some(gen), seed: Some(seed), ..Default::default() },
        load: LoadOptions { context_length: Some(context), gpu, keep_alive: None },
        think: None,
        tools: Vec::new(),
    };
    let start = Instant::now();
    let mut first: Option<f64> = None;
    let stream = ctx.engine.chat(model, req);
    tokio::pin!(stream);
    loop {
        let ev = tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => return Err(CmdError::cancelled()),
            ev = stream.next() => ev,
        };
        match ev {
            None => return Err(CmdError::failed("Antwortstrom endete ohne Abschluss")),
            Some(Event::Delta { .. } | Event::Reasoning { .. }) => {
                first.get_or_insert_with(|| start.elapsed().as_secs_f64() * 1000.0);
            }
            Some(Event::Error { message }) => return Err(CmdError::failed(format!("Kontext {context}: {message}"))),
            Some(Event::Done { metrics: m }) => {
                // Die Zeit des Backends, wenn es sie meldet; sonst die am
                // Antwortstrom gemessene (enthält dann auch den Weg dorthin).
                let ttft = match (m.time_to_first_token_ms.is_known(), first) {
                    (true, _) => m.time_to_first_token_ms,
                    (false, Some(t)) => Fact::known_with_note(t, "am Antwortstrom gemessen"),
                    (false, None) => m.time_to_first_token_ms,
                };
                return Ok(BenchRun {
                    prompt_tokens: m.prompt_tokens,
                    completion_tokens: m.completion_tokens,
                    prompt_tokens_per_second: m.prompt_tokens_per_second,
                    tokens_per_second: m.tokens_per_second,
                    time_to_first_token_ms: ttft,
                    stop_reason: m.stop_reason,
                });
            }
            // Der Bench schickt keine Tools; Tool-Ereignisse kommen nicht vor.
            Some(
                Event::Status { .. }
                | Event::Heartbeat
                | Event::ToolCall { .. }
                | Event::ToolResult { .. }
                | Event::ApprovalNeeded { .. },
            ) => {}
        }
    }
}

fn as_f64(f: &Fact<u64>) -> Fact<f64> {
    f.clone().map(|v| v as f64)
}

pub async fn bench(ctx: &Ctx, args: BenchArgs) -> Result<BenchReport, CmdError> {
    check_args(&args)?;
    let model = ctx.engine.resolve(&args.model).await.map_err(CmdError::not_found)?;
    let mut notes = vec![
        "je Kontextlänge ein Aufwärmlauf (lädt das Modell, zählt nicht)".to_string(),
        "jeder Prompt beginnt anders, damit kein Prompt-Cache greift".to_string(),
    ];
    if let Some(n) = check_model_context(&args.contexts, &model)? {
        notes.push(n);
    }
    let base = base_seed();
    let total = args.contexts.len() as u32 * (args.reps + 1);
    let mut step = 0u32;
    let mut points = Vec::with_capacity(args.contexts.len());

    for (ci, &context) in args.contexts.iter().enumerate() {
        let seed = |rep: u32| base.wrapping_add(((ci as u64) << 32) | rep as u64);
        step += 1;
        ctx.report(Progress::Bench { context, run: 0, runs: args.reps, step, steps: total, note: "Aufwärmlauf, lädt das Modell".into() });
        let calib = calibration_words(context);
        let warm = one_run(ctx, &model, context, args.gpu, bench_prompt(seed(0), calib), WARMUP_GEN, seed(0)).await?;
        let tokens_per_word = match warm.prompt_tokens.get() {
            // Enthält auch Vorlage und Aufgabe: überschätzt leicht, das hält Abstand.
            Some(&t) if t > 0 => t as f64 / calib as f64,
            _ => {
                let n = format!(
                    "Kontext {context}: Backend meldet die Prompt-Länge nicht, Füllmenge mit {FALLBACK_TOKENS_PER_WORD} Tokens je Wort angesetzt"
                );
                if !notes.contains(&n) {
                    notes.push(n);
                }
                FALLBACK_TOKENS_PER_WORD
            }
        };
        let words = words_for(context, args.gen, tokens_per_word);

        let mut runs = Vec::with_capacity(args.reps as usize);
        for rep in 1..=args.reps {
            step += 1;
            ctx.report(Progress::Bench { context, run: rep, runs: args.reps, step, steps: total, note: format!("{words} Füllwörter") });
            runs.push(one_run(ctx, &model, context, args.gpu, bench_prompt(seed(rep), words), args.gen, seed(rep)).await?);
        }
        if runs.iter().any(|r| r.completion_tokens.get().is_some_and(|&n| n < args.gen as u64)) {
            notes.push(format!("Kontext {context}: das Modell hörte teils vor {} Tokens auf", args.gen));
        }
        let col = |f: fn(&BenchRun) -> Fact<f64>| summarize(&runs.iter().map(f).collect::<Vec<_>>());
        points.push(BenchPoint {
            context,
            prompt_tokens: col(|r| as_f64(&r.prompt_tokens)),
            completion_tokens: col(|r| as_f64(&r.completion_tokens)),
            prompt_tokens_per_second: col(|r| r.prompt_tokens_per_second.clone()),
            tokens_per_second: col(|r| r.tokens_per_second.clone()),
            time_to_first_token_ms: col(|r| r.time_to_first_token_ms.clone()),
            runs,
        });
    }
    Ok(BenchReport { model: model.full_name(), backend: model.backend.to_string(), gen: args.gen, reps: args.reps, points, notes })
}

command!(
    Cmd,
    "bench.run",
    "Performance-Bench",
    "Misst Prompt-Verarbeitung und Generierung (Tokens/s) sowie die Zeit bis zum ersten Token eines Modells bei mehreren Kontextlängen, mit Wiederholungen (Median, Min, Max, Standardabweichung). Jeder Prompt ist anders, damit kein Prompt-Cache greift. Lädt das Modell; dauert je nach Modell und Kontext Minuten. Was das Backend nicht meldet, kommt als Fact mit Grund.",
    Effect::Load,
    schema::object(
        json!({
            "model": schema::string("backend/id oder eindeutiger Name, siehe models.list"),
            "contexts": {
                "type": "array",
                "description": "Kontextlängen in Tokens, z. B. [2048, 8192]; je eine Messreihe",
                "items": schema::integer("Kontextlänge", 1, MAX_CONTEXT as u64),
                "minItems": 1,
                "maxItems": MAX_CONTEXTS,
            },
            "gen": schema::integer("Zu erzeugende Tokens je Lauf (Vorgabe 128)", 1, MAX_GEN as u64),
            "reps": schema::integer("Wiederholungen je Kontextlänge (Vorgabe 3)", 1, MAX_REPS as u64),
            "gpu": schema::one_of("GPU-Anteil", &["auto", "max", "off"]),
        }),
        &["model", "contexts"]
    ),
    bench
);

#[cfg(test)]
mod tests {
    use super::*;

    fn args(contexts: &[u32]) -> BenchArgs {
        BenchArgs { model: "x".into(), contexts: contexts.to_vec(), gen: 128, reps: 3, gpu: GpuMode::Auto }
    }

    fn entry(ctx: Fact<u64>, state: ModelState) -> ModelEntry {
        ModelEntry {
            backend: "llmcraft",
            id: "m".into(),
            state,
            architecture: Fact::unknown("-"),
            parameter_size: Fact::unknown("-"),
            quantization: Fact::unknown("-"),
            disk_bytes: Fact::unknown("-"),
            vram_bytes: Fact::unknown("-"),
            context_length: ctx,
            pinned: Fact::unknown("-"),
            keep_alive_remaining_s: Fact::unknown("-"),
            thinking: Fact::unknown("-"),
            tools: Fact::unknown("-"),
            embedding: Fact::unknown("-"),
            path: None,
        }
    }

    #[test]
    fn median_of_odd_and_even_counts() {
        assert_eq!(Stat::of(&[3.0, 1.0, 2.0]).unwrap().median, 2.0);
        assert_eq!(Stat::of(&[4.0, 1.0, 3.0, 2.0]).unwrap().median, 2.5);
    }

    #[test]
    fn spread_is_sample_stddev() {
        let s = Stat::of(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]).unwrap();
        assert_eq!((s.min, s.max, s.n), (2.0, 9.0, 8));
        // Mittel 5, Quadratsumme 32, n-1 = 7
        assert!((s.stddev.unwrap() - (32.0f64 / 7.0).sqrt()).abs() < 1e-12);
        assert!(s.spread_percent().unwrap() > 0.0);
    }

    #[test]
    fn single_value_has_no_spread() {
        let s = Stat::of(&[5.0]).unwrap();
        assert_eq!(s.stddev, None);
        assert_eq!(s.spread_percent(), None);
        assert!(Stat::of(&[]).is_none());
        assert!(Stat::of(&[f64::NAN]).is_none());
    }

    #[test]
    fn missing_values_keep_their_reason() {
        let all: Vec<Fact<f64>> = vec![Fact::unsupported("Backend meldet das nicht"); 3];
        let s = summarize(&all);
        assert_eq!(s.value, None);
        assert_eq!(s.certainty, Certainty::Unsupported);
        assert_eq!(s.note.as_deref(), Some("Backend meldet das nicht"));

        let some = vec![Fact::known(10.0), Fact::unknown("Prompt kam ganz aus dem Cache"), Fact::known(20.0)];
        let s = summarize(&some);
        assert_eq!(s.get().unwrap().median, 15.0);
        assert!(s.note.unwrap().starts_with("1 von 3 Läufen ohne Wert"));

        assert_eq!(summarize(&[Fact::known(1.0)]).note, None);
    }

    #[test]
    fn nonsense_arguments_are_rejected_with_reason() {
        assert!(check_args(&args(&[2048, 8192])).is_ok());
        let e = check_args(&args(&[0])).unwrap_err();
        assert_eq!(e.kind, crate::ErrorKind::InvalidArgs);
        assert!(e.message.contains("0"));
        assert!(check_args(&args(&[])).is_err());
        assert!(check_args(&args(&[2048, 2048])).unwrap_err().message.contains("doppelt"));
        assert!(check_args(&args(&[200])).unwrap_err().message.contains("keinen Platz"));
        assert!(check_args(&args(&[MAX_CONTEXT + 1])).is_err());
        assert!(check_args(&BenchArgs { gen: 0, ..args(&[2048]) }).is_err());
        assert!(check_args(&BenchArgs { reps: 0, ..args(&[2048]) }).is_err());
        assert!(check_args(&BenchArgs { reps: MAX_REPS + 1, ..args(&[2048]) }).is_err());
    }

    #[test]
    fn context_above_model_limit_is_rejected() {
        let m = entry(Fact::known(4096), ModelState::NotLoaded);
        assert!(check_model_context(&[2048, 4096], &m).unwrap().is_none());
        let e = check_model_context(&[2048, 8192], &m).unwrap_err();
        assert!(e.message.contains("8192") && e.message.contains("4096"));
        // Unbekannte Grenze oder geladenes Modell: nicht ablehnen, aber sagen.
        assert!(check_model_context(&[8192], &entry(Fact::unknown("?"), ModelState::NotLoaded)).unwrap().is_some());
        assert!(check_model_context(&[8192], &entry(Fact::known(2048), ModelState::Loaded)).unwrap().is_some());
    }

    #[test]
    fn prompts_differ_from_the_first_word() {
        let a = bench_prompt(1, 50);
        let b = bench_prompt(2, 50);
        assert_ne!(a.split(' ').nth(1), b.split(' ').nth(1));
        assert_eq!(a, bench_prompt(1, 50));
        assert_eq!(a.split_whitespace().count(), bench_prompt(3, 50).split_whitespace().count());
    }

    #[test]
    fn filler_leaves_room_for_generation() {
        let w = words_for(2048, 128, 1.5);
        assert!((w as f64 * 1.5) < (2048 - 128) as f64);
        assert!(words_for(256, 128, 100.0) >= 1);
    }

    #[test]
    fn warmup_fits_small_contexts() {
        assert_eq!(calibration_words(32768), CALIBRATION_WORDS);
        let w = calibration_words(MIN_PROMPT_ROOM + 1);
        assert!(w >= 1 && (w as f64 * FALLBACK_TOKENS_PER_WORD) < MIN_PROMPT_ROOM as f64);
    }

    #[test]
    fn args_from_json_use_defaults() {
        let a: BenchArgs = crate::parse_args(json!({"model": "m", "contexts": [2048]})).unwrap();
        assert_eq!((a.gen, a.reps), (128, 3));
        assert!(crate::parse_args::<BenchArgs>(json!({"model": "m"})).is_err());
    }
}
