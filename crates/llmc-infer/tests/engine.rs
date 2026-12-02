//! Die Engine von außen geprüft, mit winzigen Modellen aus `common`:
//! Ergebnisse gegen llama.cpp, die Wege durch den KV-Cache und der Umgang
//! mit defekten Dateien.

mod common;

use common::{golden_tokens, tiny_model, Faults, TempFile, VARIANTS};
use llmc_infer::{GenEvent, GenerateParams, Model, Msg, Role, SamplerConfig, Session, StopReason};

/// Kleinste Kosinus-Ähnlichkeit je Position und größte Abweichung in Streuungen der Referenz.
fn compare(got: &[f32], want: &[f32], n_vocab: usize) -> (f32, f32) {
    assert_eq!(got.len(), want.len());
    let sigma = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt() as f32;
    let (mut cos_min, mut worst) = (1f32, 0f32);
    for (a, r) in got.chunks_exact(n_vocab).zip(want.chunks_exact(n_vocab)) {
        let (mut dot, mut na, mut nr) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(r) {
            dot += *x as f64 * *y as f64;
            na += (*x as f64).powi(2);
            nr += (*y as f64).powi(2);
            worst = worst.max((x - y).abs() / sigma);
        }
        cos_min = cos_min.min((dot / (na.sqrt() * nr.sqrt())) as f32);
    }
    (cos_min, worst)
}

fn load(variant: &str) -> (Model, TempFile) {
    let file = TempFile::new("model.gguf", &tiny_model(variant, Faults::default()));
    (Model::load(&file.0).unwrap_or_else(|e| panic!("{variant}: {e}")), file)
}

/// Alle Architekturen liefern dieselben Logits wie llama.cpp (Referenz in
/// `tests/data`, erzeugt mit `tests/tools/make_reference.py`).
#[test]
fn logits_match_llama_cpp() {
    for variant in VARIANTS {
        let (model, _file) = load(variant);
        let nv = model.cfg.n_vocab;
        let tokens = golden_tokens(nv);
        let want = common::read_f32(&common::data_dir().join(format!("logits-{variant}.bin")));
        let mut cache = model.new_cache(common::CTX as usize);
        let got = model.forward(&tokens, &mut cache, true).unwrap();
        let (cos, worst) = compare(&got, &want, nv);
        assert!(cos > 0.9999 && worst < 0.02, "{variant}: cos_min={cos} max|Δ|/σ={worst}");
    }
}

/// Ob am Stück, Token für Token oder nach dem Zurückschneiden des Caches
/// gerechnet wird: das Ergebnis ist dasselbe.
#[test]
fn cache_paths_agree() {
    for variant in VARIANTS {
        let (model, _file) = load(variant);
        let nv = model.cfg.n_vocab;
        let tokens = golden_tokens(nv);
        let mut c1 = model.new_cache(64);
        let all = model.forward(&tokens, &mut c1, true).unwrap();
        let last = &all[(tokens.len() - 1) * nv..];

        let mut c2 = model.new_cache(64);
        let mut step = Vec::new();
        for &t in &tokens {
            step = model.forward(&[t], &mut c2, false).unwrap();
        }
        let (cos, worst) = compare(&step, last, nv);
        assert!(cos > 0.99999 && worst < 0.01, "{variant} einzeln: cos={cos} Δ={worst}");

        // Erst ohne Logits füttern, dann zurückschneiden und den Rest neu rechnen.
        let mut c3 = model.new_cache(64);
        model.feed(&tokens[..35], &mut c3).unwrap();
        c3.truncate(20, &model.cfg);
        assert_eq!(c3.len, 20);
        let redo = model.forward(&tokens[20..], &mut c3, false).unwrap();
        let (cos, worst) = compare(&redo, last, nv);
        assert!(cos > 0.99999 && worst < 0.01, "{variant} nach Zurückschneiden: cos={cos} Δ={worst}");
    }
}

#[test]
fn forward_rejects_bad_input_without_panicking() {
    let (model, _file) = load("llama");
    let mut cache = model.new_cache(4);
    assert!(model.forward(&[1, 5, 6, 7, 8], &mut cache, false).unwrap_err().contains("Kontext voll"));
    assert!(model.forward(&[10_000], &mut cache, false).unwrap_err().contains("außerhalb des Vokabulars"));
    assert!(model.forward(&[], &mut cache, false).is_err());
    assert_eq!(cache.len, 0, "ein abgelehnter Aufruf lässt den Cache unberührt");
}

/// Dateien, deren Gewichte nicht zu den Metadaten passen, scheitern beim Laden
/// mit einer Meldung, nicht später mit einem Absturz.
#[test]
fn broken_files_are_rejected_at_load() {
    let bad = TempFile::new("bad.gguf", &tiny_model("llama", Faults { wrong_embedding_length: true, ..Default::default() }));
    let err = Model::load(&bad.0).err().expect("muss scheitern");
    assert!(err.contains("token_embd.weight") && err.contains("Form"), "{err}");

    let bias = TempFile::new("bias.gguf", &tiny_model("llama", Faults { stray_bias: true, ..Default::default() }));
    let err = Model::load(&bias.0).err().expect("muss scheitern");
    assert!(err.contains("attn_output.bias"), "{err}");

    let good = tiny_model("llama", Faults::default());
    let cut = TempFile::new("cut.gguf", &good[..good.len() / 2]);
    assert!(Model::load(&cut.0).err().expect("muss scheitern").contains("Dateiende"));
    let junk = TempFile::new("junk.gguf", b"kein GGUF");
    assert!(Model::load(&junk.0).is_err());
    // Jede Kürzung des Kopfes ergibt einen Fehler, nie einen Absturz.
    for len in (0..2000.min(good.len())).step_by(37) {
        let f = TempFile::new("head.gguf", &good[..len]);
        assert!(Model::load(&f.0).is_err(), "Länge {len}");
    }
}

fn greedy(max_tokens: usize) -> GenerateParams {
    GenerateParams {
        sampler: SamplerConfig { temperature: 0.0, ..Default::default() },
        max_tokens: Some(max_tokens),
        ..Default::default()
    }
}

fn answer(s: &mut Session, msgs: &[Msg], p: &GenerateParams) -> (String, llmc_infer::Stats) {
    let mut text = String::new();
    let stats = s
        .chat(msgs, p, |ev| {
            if let GenEvent::Content(t) | GenEvent::Reasoning(t) = ev {
                text.push_str(&t);
            }
            true
        })
        .unwrap();
    (text, stats)
}

/// Eine Folgefrage rechnet nur den neuen Teil und kommt zum selben Ergebnis
/// wie eine frische Sitzung.
#[test]
fn session_reuses_the_cache() {
    let file = TempFile::new("model.gguf", &tiny_model("llama", Faults::default()));
    let mut s = Session::load(&file.0, 4096).unwrap();
    assert_eq!(s.context(), common::CTX as usize, "Kontext wird auf die Trainingslänge begrenzt");

    let first = [Msg { role: Role::User, content: "abc" }];
    let (a1, st1) = answer(&mut s, &first, &greedy(6));
    assert_eq!(st1.reused_tokens, 0);
    assert_eq!((st1.completion_tokens, st1.stop), (6, StopReason::Length));

    let second = [first[0].clone_msg(), Msg { role: Role::Assistant, content: &a1 }, Msg { role: Role::User, content: "xyz" }];
    let (a2, st2) = answer(&mut s, &second, &greedy(6));
    assert!(st2.reused_tokens >= st1.prompt_tokens, "Präfix wiederverwendet: {} von {}", st2.reused_tokens, st2.prompt_tokens);

    let mut fresh = Session::load(&file.0, 4096).unwrap();
    let (b2, st3) = answer(&mut fresh, &second, &greedy(6));
    assert_eq!(st3.reused_tokens, 0);
    assert_eq!(a2, b2, "mit und ohne Cache dieselbe Antwort");
}

/// Der Empfänger kann schon während des Prompts abbrechen; danach ist die
/// Sitzung weiter benutzbar.
#[test]
fn prompt_can_be_cancelled() {
    let file = TempFile::new("model.gguf", &tiny_model("llama", Faults::default()));
    let mut s = Session::load(&file.0, 128).unwrap();
    let long = "abcdefghij".repeat(9);
    let msgs = [Msg { role: Role::User, content: &long }];
    let mut seen = 0;
    let stats = s
        .chat(&msgs, &greedy(4), |ev| {
            seen += 1;
            !matches!(ev, GenEvent::Prompt { .. })
        })
        .unwrap();
    assert_eq!((seen, stats.stop, stats.completion_tokens), (1, StopReason::Cancelled, 0));

    let (_, again) = answer(&mut s, &msgs, &greedy(4));
    assert!(again.reused_tokens > 0, "der schon gerechnete Anfang bleibt nutzbar");
    assert_eq!(again.completion_tokens, 4);
}

#[test]
fn context_limits_are_reported() {
    let file = TempFile::new("model.gguf", &tiny_model("llama", Faults { ctx: Some(32), ..Default::default() }));
    let mut s = Session::load(&file.0, 32).unwrap();
    let long = "abcdefghij".repeat(5);
    let err = s.chat(&[Msg { role: Role::User, content: &long }], &greedy(4), |_| true).unwrap_err();
    assert!(err.contains("Kontext"), "{err}");
    // Ein kurzer Prompt füllt den Kontext bis zum Rand und endet dann sauber.
    let (_, st) = answer(&mut s, &[Msg { role: Role::User, content: "ab" }], &greedy(1000));
    assert!(matches!(st.stop, StopReason::ContextFull | StopReason::Stop), "{:?}", st.stop);
    assert!(st.prompt_tokens + st.completion_tokens <= 32);
}

trait CloneMsg<'a> {
    fn clone_msg(&self) -> Msg<'a>;
}

impl<'a> CloneMsg<'a> for Msg<'a> {
    fn clone_msg(&self) -> Msg<'a> {
        Msg { role: self.role, content: self.content }
    }
}

/// Die Zustände, aus denen die Embeddings entstehen, sind genau die, aus denen
/// die (gegen llama.cpp geprüften) Logits entstehen: Zustand mal Ausgabematrix
/// ergibt die Logits.
#[test]
fn hidden_states_give_the_logits() {
    for variant in VARIANTS {
        let (model, _file) = load(variant);
        if model.cfg.final_softcap.is_some() {
            continue; // Gemma 2 deckelt die Logits danach noch
        }
        let (nv, d) = (model.cfg.n_vocab, model.cfg.n_embd);
        let tokens = golden_tokens(nv);
        let hidden = model.hidden(&tokens, &mut model.new_cache(64)).unwrap();
        assert_eq!(hidden.len(), tokens.len() * d);
        let logits = model.forward(&tokens, &mut model.new_cache(64), true).unwrap();

        let out = model.file.tensors.get("output.weight").or_else(|| model.file.tensors.get("token_embd.weight")).unwrap();
        let mut w = vec![0f32; nv * d];
        llmc_infer::quant::dequantize_row(out.ty, model.file.data(out), &mut w);
        let mut mine = Vec::with_capacity(tokens.len() * nv);
        for h in hidden.chunks_exact(d) {
            mine.extend(w.chunks_exact(d).map(|row| row.iter().zip(h).map(|(a, b)| a * b).sum::<f32>()));
        }
        let (cos, worst) = compare(&mine, &logits, nv);
        assert!(cos > 0.9999 && worst < 0.01, "{variant}: cos={cos} Δ={worst}");
    }
}

fn embed_model(variant: &str, pooling: Option<u32>, causal: Option<bool>) -> TempFile {
    TempFile::new("embed.gguf", &tiny_model(variant, Faults { pooling, causal, add_eos: true, ..Default::default() }))
}

/// Ein Decoder-Embedding-Modell (wie Qwen3-Embedding: Last-Token-Pooling, EOS
/// am Ende) liefert einen normierten Vektor aus dem letzten Zustand.
#[test]
fn embeddings_from_a_decoder() {
    let file = embed_model("qwen3", Some(3), None);
    let s = Session::load(&file.0, 128).unwrap();
    assert_eq!(s.pooling(), Ok(llmc_infer::Pooling::Last));
    let tokens = s.embed_tokens("abc");
    assert_eq!(tokens.first(), Some(&1), "BOS vorn");
    assert_eq!(tokens.last(), Some(&2), "EOS hinten, weil das Modell es will");

    let e = s.embed("abc").unwrap();
    assert_eq!(e.tokens, tokens.len());
    assert_eq!(e.vector.len(), s.model.cfg.n_embd);
    let len: f32 = e.vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((len - 1.0).abs() < 1e-5, "Länge {len}");

    // Von Hand: letzter Zustand, normiert.
    let d = s.model.cfg.n_embd;
    let hidden = s.model.hidden(&tokens, &mut s.model.new_cache(tokens.len())).unwrap();
    let mut want = hidden[hidden.len() - d..].to_vec();
    llmc_infer::embed::l2_normalize(&mut want);
    let diff = e.vector.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(diff < 1e-6, "{diff}");

    // Gleicher Text, gleicher Vektor; anderer Text, anderer Vektor.
    assert_eq!(s.embed("abc").unwrap().vector, e.vector);
    assert_ne!(s.embed("xyz").unwrap().vector, e.vector);
    // Zu lang für den Kontext: mit Grund abgelehnt.
    let long = "ab ".repeat(200);
    assert!(s.embed(&long).unwrap_err().contains("Kontext"));
}

#[test]
fn mean_and_cls_pooling() {
    for (p, name) in [(1, "mean"), (2, "cls")] {
        let file = embed_model("llama", Some(p), None);
        let s = Session::load(&file.0, 128).unwrap();
        assert_eq!(s.pooling().unwrap().as_str(), name);
        let tokens = s.embed_tokens("hallo welt");
        let d = s.model.cfg.n_embd;
        let hidden = s.model.hidden(&tokens, &mut s.model.new_cache(tokens.len())).unwrap();
        let mut want = llmc_infer::embed::pool(&hidden, d, s.pooling().unwrap());
        llmc_infer::embed::l2_normalize(&mut want);
        assert_eq!(s.embed("hallo welt").unwrap().vector, want);
    }
}

/// Chat-Modelle, Reranker, bidirektionale Modelle und Encoder werden mit Grund abgelehnt.
#[test]
fn non_embedding_models_are_rejected() {
    let chat = TempFile::new("chat.gguf", &tiny_model("qwen3", Faults::default()));
    let s = Session::load(&chat.0, 128).unwrap();
    assert!(s.embed("x").unwrap_err().contains("pooling_type fehlt"));

    let rank = embed_model("qwen3", Some(4), None);
    assert!(Session::load(&rank.0, 128).unwrap().embed("x").unwrap_err().contains("Reranker"));
    let none = embed_model("qwen3", Some(0), None);
    assert!(Session::load(&none.0, 128).unwrap().embed("x").unwrap_err().contains("none"));
    let bidi = embed_model("qwen2", Some(1), Some(false));
    assert!(Session::load(&bidi.0, 128).unwrap().embed("x").unwrap_err().contains("bidirektional"));

    let h = llmc_gguf::read_header_from_file(&chat.0).unwrap().unwrap();
    assert!(llmc_infer::check_support(&h).is_ok());
    assert!(llmc_infer::embed::encoder_reason("nomic-bert").contains("Encoder"));
    assert!(llmc_infer::embed::is_encoder_arch("bert"));
}
