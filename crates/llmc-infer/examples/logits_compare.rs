//! Vergleicht die Logits der eigenen Engine mit einer Referenzdatei
//! (f32, alle Positionen hintereinander), z. B. aus llama.cpp.
//!
//! cargo run -p llmc-infer --release --example logits_compare -- modell.gguf ref.bin 1 2 3 …

// Prüfwerkzeug, kein Produktcode: ein Abbruch mit Meldung ist hier das gewünschte Verhalten.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]


use llmc_infer::Model;
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = Model::load(Path::new(&args[1])).expect("Modell");
    let reference: Vec<f32> = std::fs::read(&args[2])
        .expect("Referenz")
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let tokens: Vec<u32> = args[3..].iter().map(|s| s.parse().unwrap()).collect();
    let nv = model.cfg.n_vocab;

    // 1) alle Tokens in einem Durchgang
    let mut cache = model.new_cache(512);
    let all = model.forward(&tokens, &mut cache, true).expect("forward");
    if let Ok(dump) = std::env::var("DUMP") {
        let bytes: Vec<u8> = all.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dump, bytes).expect("DUMP schreiben");
    }
    // 2) Hälfte als Block, Rest Token für Token (KV-Cache-Pfad)
    let mut cache2 = model.new_cache(512);
    let half = tokens.len() / 2;
    let mut last = model.forward(&tokens[..half], &mut cache2, false).unwrap();
    for &t in &tokens[half..] {
        last = model.forward(&[t], &mut cache2, false).unwrap();
    }

    let mut worst_cos: f32 = 1.0;
    let mut argmax_ok = 0;
    let mut max_rel = 0f32;
    for p in 0..tokens.len() {
        let a = &all[p * nv..(p + 1) * nv];
        let r = &reference[p * nv..(p + 1) * nv];
        let (mut dot, mut na, mut nr, mut maxd) = (0f64, 0f64, 0f64, 0f32);
        for (x, y) in a.iter().zip(r) {
            dot += (*x as f64) * (*y as f64);
            na += (*x as f64).powi(2);
            nr += (*y as f64).powi(2);
            maxd = maxd.max((x - y).abs());
        }
        let cos = (dot / (na.sqrt() * nr.sqrt())) as f32;
        let std = (nr / nv as f64).sqrt() as f32;
        worst_cos = worst_cos.min(cos);
        max_rel = max_rel.max(maxd / std);
        if llmc_infer::sampler::argmax(a) == llmc_infer::sampler::argmax(r) {
            argmax_ok += 1;
        }
    }
    let lp = tokens.len() - 1;
    let r_last = &reference[lp * nv..(lp + 1) * nv];
    let inc_diff = last.iter().zip(r_last).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let std_last = (r_last.iter().map(|v| v * v).sum::<f32>() / nv as f32).sqrt();
    println!(
        "{}: cos_min={worst_cos:.6} max|Δ|/σ={max_rel:.4} argmax {argmax_ok}/{} inkrementell max|Δ|/σ={:.4}",
        Path::new(&args[1]).file_name().unwrap().to_string_lossy(),
        tokens.len(),
        inc_diff / std_last
    );
}
