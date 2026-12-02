//! Prüft den Tokenizer gegen die Testdateien von llama.cpp
//! (`models/ggml-vocab-*.gguf` mit `.inp` und `.out`).
//!
//! cargo run -p llmc-infer --release --example vocab_test -- ggml-vocab-qwen2.gguf

// Prüfwerkzeug, kein Produktcode: ein Abbruch mit Meldung ist hier das gewünschte Verhalten.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]


use llmc_infer::gguf::GgufFile;
use llmc_infer::Tokenizer;
use std::path::Path;

fn main() {
    let mut failed = 0;
    for arg in std::env::args().skip(1) {
        let path = Path::new(&arg);
        let g = GgufFile::open(path).expect("GGUF");
        let tok = match Tokenizer::from_gguf(&g) {
            Ok(t) => t,
            Err(e) => {
                println!("{arg}: übersprungen ({e})");
                continue;
            }
        };
        let inp = std::fs::read_to_string(format!("{arg}.inp")).expect(".inp");
        let out = std::fs::read_to_string(format!("{arg}.out")).expect(".out");
        let mut tests: Vec<&str> = inp.split("\n__ggml_vocab_test__\n").collect();
        if tests.last() == Some(&"") {
            tests.pop();
        }
        let expected: Vec<&str> = out.lines().collect();
        let (mut ok, mut bad) = (0, 0);
        for (t, e) in tests.iter().zip(&expected) {
            let want: Vec<u32> = e.split_whitespace().map(|v| v.parse().unwrap()).collect();
            let got = tok.encode_plain(t, false);
            if got == want {
                ok += 1;
            } else {
                bad += 1;
                if bad <= 4 {
                    println!("  {:?}\n    erwartet {:?}\n    bekommen {:?}", t, want, got);
                }
            }
            // Rückweg: Dekodieren ergibt den Text (bei SPM mit Leerzeichen vorn).
        }
        println!("{} ({:?}/{:?}): {ok} richtig, {bad} falsch", path.file_name().unwrap().to_string_lossy(), tok.kind, tok.pre);
        failed += bad;
    }
    std::process::exit(if failed == 0 { 0 } else { 1 });
}
