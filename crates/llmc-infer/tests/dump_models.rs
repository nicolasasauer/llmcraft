//! Schreibt die Testmodelle auf die Platte, damit `tests/tools/make_reference.py`
//! mit llama.cpp die Referenz-Logits dazu rechnen kann.
//!
//! LLMC_DUMP_MODELS=ordner cargo test -p llmc-infer --test dump_models -- --ignored

// Prüfwerkzeug, kein Produktcode: ein Abbruch mit Meldung ist hier das gewünschte Verhalten.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]


mod common;

#[test]
#[ignore = "nur zum Erneuern der Referenzdaten"]
fn dump_models() {
    let dir = std::path::PathBuf::from(std::env::var("LLMC_DUMP_MODELS").expect("LLMC_DUMP_MODELS setzen"));
    std::fs::create_dir_all(&dir).unwrap();
    for v in common::VARIANTS {
        std::fs::write(dir.join(format!("{v}.gguf")), common::tiny_model(v, Default::default())).unwrap();
    }
    let toks: Vec<String> = common::golden_tokens(common::vocab().len()).iter().map(u32::to_string).collect();
    std::fs::write(dir.join("tokens.txt"), toks.join(" ")).unwrap();
}
