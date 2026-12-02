//! Entpackt einen Tensor und schreibt ihn als f32 (zum Vergleich mit gguf-py).

// Prüfwerkzeug, kein Produktcode: ein Abbruch mit Meldung ist hier das gewünschte Verhalten.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use llmc_infer::gguf::GgufFile;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let g = GgufFile::open(std::path::Path::new(&a[1])).unwrap();
    let t = &g.tensors[&a[2]];
    let cols = t.dims[0];
    let rows = t.elements() / cols;
    let data = g.data(t);
    let rb = t.ty.row_bytes(cols);
    let mut out = Vec::new();
    let mut row = vec![0f32; cols];
    for r in 0..rows {
        llmc_infer::quant::dequantize_row(t.ty, &data[r * rb..(r + 1) * rb], &mut row);
        out.extend(row.iter().flat_map(|v| v.to_le_bytes()));
    }
    std::fs::write(&a[3], out).unwrap();
    println!("{} {:?} {}", a[2], t.dims, t.ty.name());
}
