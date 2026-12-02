//! Misst Prompt-Verarbeitung und Generierung in Tokens/s.
//!
//! cargo run -p llmc-infer --release --example bench -- modell.gguf [prompt_tokens] [gen_tokens]

// Prüfwerkzeug, kein Produktcode: ein Abbruch mit Meldung ist hier das gewünschte Verhalten.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]


use llmc_infer::Model;
use std::path::Path;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let pp: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(128);
    let tg: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);
    let t = Instant::now();
    let model = Model::load(Path::new(&args[1])).expect("Modell");
    println!("geladen in {:.2} s, {} Threads, Rechenkern {}", t.elapsed().as_secs_f64(), llmc_infer::threads(), llmc_infer::kernel().name());
    // Feste Folge, auf das Vokabular des Modells begrenzt (auch für winzige Testmodelle).
    let nv = model.cfg.n_vocab as u32;
    let tokens: Vec<u32> = (0..pp as u32).map(|i| (100 + i * 7) % nv).collect();
    let mut cache = model.new_cache(pp + tg + 8);
    let t = Instant::now();
    let mut logits = model.forward(&tokens, &mut cache, false).unwrap();
    let pp_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    for _ in 0..tg {
        let tok = llmc_infer::sampler::argmax(&logits);
        logits = model.forward(&[tok], &mut cache, false).unwrap();
    }
    let tg_s = t.elapsed().as_secs_f64();
    println!("pp{pp}: {:.1} t/s   tg{tg}: {:.2} t/s", pp as f64 / pp_s, tg as f64 / tg_s);
}
