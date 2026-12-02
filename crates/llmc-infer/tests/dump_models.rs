//! Schreibt die Testmodelle auf die Platte, damit `tests/tools/make_reference.py`
//! mit llama.cpp die Referenz-Logits dazu rechnen kann.
//!
//! LLMC_DUMP_MODELS=ordner cargo test -p llmc-infer --test dump_models -- --ignored

mod common;

#[test]
#[ignore = "nur zum Erneuern der Referenzdaten"]
fn dump_models() {
    let dir = std::path::PathBuf::from(std::env::var("LLMC_DUMP_MODELS").expect("LLMC_DUMP_MODELS setzen"));
    std::fs::create_dir_all(&dir).unwrap();
    for v in common::VARIANTS {
        std::fs::write(dir.join(format!("{v}.gguf")), common::tiny_model(v, Default::default())).unwrap();
    }
    // Embedding-Modell wie Qwen3-Embedding: Last-Token-Pooling, EOS am Ende.
    let embed = common::Faults { pooling: Some(3), add_eos: true, ..Default::default() };
    std::fs::write(dir.join("qwen3-embed.gguf"), common::tiny_model("qwen3", embed)).unwrap();
    let toks: Vec<String> = common::golden_tokens(common::vocab().len()).iter().map(u32::to_string).collect();
    std::fs::write(dir.join("tokens.txt"), toks.join(" ")).unwrap();
}
