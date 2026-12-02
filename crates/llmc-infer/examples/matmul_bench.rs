//! Misst das Matrixprodukt allein (ohne Modell), in Rechenschritten pro Sekunde.
//! Zeigt, was Rechenkern und Thread-Zahl auf diesem Rechner hergeben.
//!
//! cargo run -p llmc-infer --release --example matmul_bench
//! LLMCRAFT_THREADS=1 … für einen Kern, LLMCRAFT_NO_SIMD=1 … ohne SIMD-Kern

// Prüfwerkzeug, kein Produktcode: ein Abbruch mit Meldung ist hier das gewünschte Verhalten.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use llmc_infer::ops::{QMatrix, matmul};
use llmc_infer::quant::{Acts, GgmlType};
use std::time::Instant;
fn main() {
    let (rows, cols) = (4096usize, 1024usize);
    let wf: Vec<f32> = (0..rows * cols).map(|i| ((i * 2654435761usize) % 1000) as f32 / 1000.0 - 0.5).collect();
    let bytes: Vec<u8> = wf.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut q8 = Vec::new();
    for b in 0..rows * cols / 32 {
        q8.extend_from_slice(&[0x00, 0x3c]);
        for i in 0..32 {
            q8.push(((b * 7 + i * 13) % 255) as u8);
        }
    }
    for &(name, ty, data) in &[("F32", GgmlType::F32, &bytes), ("Q8_0", GgmlType::Q8_0, &q8)] {
        let w = QMatrix { ty, data, rows, cols };
        for n in [1usize, 32] {
            let x: Vec<f32> = (0..n * cols).map(|i| (i % 97) as f32 / 97.0 - 0.5).collect();
            let mut out = vec![0f32; n * rows];
            let reps = if n == 1 { 200 } else { 20 };
            let t = Instant::now();
            let mut tq = 0.0;
            for _ in 0..reps {
                let t1 = Instant::now();
                let a = Acts::new(&x, n, true);
                tq += t1.elapsed().as_secs_f64();
                matmul(&w, &a, &mut out);
            }
            let s = t.elapsed().as_secs_f64();
            println!(
                "{name:5} {n:2} Token(s): {:6.2} GFLOP/s ({} Threads, Kern {}), Aktivierungen vorbereiten {:.0} %",
                (2 * rows * cols * n * reps) as f64 / s / 1e9,
                llmc_infer::threads(),
                llmc_infer::kernel().name(),
                100.0 * tq / s
            );
        }
    }
}
