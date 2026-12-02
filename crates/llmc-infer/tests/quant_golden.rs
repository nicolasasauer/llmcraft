//! Jeder Quantisierungstyp gegen Daten von außen: Zeilen, die llama.cpp
//! quantisiert hat, mit den exakt entpackten Werten aus gguf-py
//! (`tests/data/quant-golden.gguf`, erzeugt mit `tests/tools/make_reference.py`).

// Prüfwerkzeug, kein Produktcode: ein Abbruch mit Meldung ist hier das gewünschte Verhalten.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]


mod common;

use llmc_infer::gguf::GgufFile;
use llmc_infer::ops::{matmul, QMatrix};
use llmc_infer::quant::{dequantize_row, Acts};

const TYPES: [&str; 12] = ["F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"];

#[test]
fn every_type_unpacks_exactly() {
    let g = GgufFile::open(&common::data_dir().join("quant-golden.gguf")).unwrap();
    assert!(g.unsupported.is_empty(), "{:?}", g.unsupported);
    for ty in TYPES {
        let w = g.tensors.get(&format!("w.{ty}")).unwrap_or_else(|| panic!("w.{ty} fehlt"));
        let r = g.tensors.get(&format!("ref.{ty}")).unwrap();
        assert_eq!(w.ty.name(), ty);
        let (cols, rows) = (w.dims[0], w.dims[1]);
        let mut want = vec![0f32; rows * cols];
        dequantize_row(r.ty, g.data(r), &mut want);
        let m = QMatrix { ty: w.ty, data: g.data(w), rows, cols };
        let mut got = vec![0f32; cols];
        for row in 0..rows {
            m.dequantize_row(row, &mut got);
            for (i, (a, b)) in got.iter().zip(&want[row * cols..]).enumerate() {
                assert!((a - b).abs() <= 1e-6 * b.abs().max(1e-3), "{ty} Zeile {row} Wert {i}: {a} statt {b}");
            }
        }
    }
}

/// Das Matrixprodukt auf den quantisierten Zeilen trifft das Ergebnis der
/// exakten Gewichte bis auf das Rauschen der int8-Aktivierungen.
#[test]
fn matmul_matches_exact_weights() {
    let g = GgufFile::open(&common::data_dir().join("quant-golden.gguf")).unwrap();
    for ty in TYPES {
        let w = &g.tensors[&format!("w.{ty}")];
        let r = &g.tensors[&format!("ref.{ty}")];
        let (cols, rows) = (w.dims[0], w.dims[1]);
        let mut exact = vec![0f32; rows * cols];
        dequantize_row(r.ty, g.data(r), &mut exact);
        let n = 3;
        let x: Vec<f32> = (0..n * cols).map(|i| ((i * 7919) % 2003) as f32 / 1000.0 - 1.0).collect();
        let mut got = vec![0f32; n * rows];
        matmul(&QMatrix { ty: w.ty, data: g.data(w), rows, cols }, &Acts::new(&x, n, true), &mut got);
        for t in 0..n {
            let xt = &x[t * cols..(t + 1) * cols];
            for row in 0..rows {
                let wr = &exact[row * cols..(row + 1) * cols];
                let want: f32 = wr.iter().zip(xt).map(|(a, b)| a * b).sum();
                // Schranke: Rundung der Aktivierungen (halbe Stufe von max|x|/127 je Wert).
                let bound = wr.iter().map(|v| v.abs()).sum::<f32>() * (1.0 / 127.0) * 0.5 + 1e-4;
                assert!((got[t * rows + row] - want).abs() <= bound, "{ty} Token {t} Zeile {row}: {} statt {want}", got[t * rows + row]);
            }
        }
    }
}
