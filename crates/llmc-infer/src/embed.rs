//! Embeddings: ein Vektor je Text aus den verborgenen Zuständen des Modells.
//!
//! Wie llama.cpp: Die Zustände nach der letzten Normierung (vor der
//! Ausgabematrix) werden nach `{arch}.pooling_type` zusammengefasst und dann
//! L2-normiert. Die eigene Engine rechnet nur kausale Decoder; Encoder wie
//! BERT oder nomic-bert lehnt sie mit Grund ab.

use crate::gguf::GgufFile;

/// Architekturen von Encoder-Modellen (bidirektionale Aufmerksamkeit), die nur
/// für Embeddings da sind. Die eigene Engine kann sie nicht rechnen.
pub const ENCODER_ARCHS: [&str; 9] = [
    "bert",
    "nomic-bert",
    "nomic-bert-moe",
    "jina-bert-v2",
    "jina-bert-v3",
    "modern-bert",
    "neo-bert",
    "t5encoder",
    "gemma-embedding",
];

/// Ist das ein Encoder-Modell (nur für Embeddings, nicht für die eigene Engine)?
pub fn is_encoder_arch(arch: &str) -> bool {
    ENCODER_ARCHS.contains(&arch)
}

/// Grund, warum die eigene Engine ein Encoder-Modell nicht rechnet.
pub fn encoder_reason(arch: &str) -> String {
    format!(
        "{arch:?} ist ein Encoder-Modell (bidirektionale Aufmerksamkeit); die eigene Engine rechnet nur Decoder. \
         Über LM Studio, Ollama oder llama-server nutzen oder ein Decoder-Embedding-Modell wie Qwen3-Embedding nehmen"
    )
}

/// Wie die Zustände der Tokens zu einem Vektor werden (`{arch}.pooling_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pooling {
    /// Mittelwert über alle Tokens.
    Mean,
    /// Erstes Token.
    Cls,
    /// Letztes Token (z. B. Qwen3-Embedding).
    Last,
}

impl Pooling {
    /// Aus dem Zahlenwert in der Datei (wie `llama_pooling_type` in llama.cpp).
    pub fn from_gguf(v: u64) -> Result<Self, String> {
        match v {
            1 => Ok(Pooling::Mean),
            2 => Ok(Pooling::Cls),
            3 => Ok(Pooling::Last),
            0 => Err("pooling_type ist \"none\": das Modell liefert Vektoren je Token, kein Embedding des ganzen Textes".into()),
            4 => Err("pooling_type ist \"rank\": das ist ein Reranker, kein Embedding-Modell".into()),
            n => Err(format!("pooling_type {n} ist unbekannt")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Pooling::Mean => "mean",
            Pooling::Cls => "cls",
            Pooling::Last => "last",
        }
    }
}

/// Liest das Pooling eines Embedding-Modells. `Err` nennt den Grund, warum die
/// Datei kein Embedding-Modell ist, das die eigene Engine rechnen kann.
pub fn pooling_of(file: &GgufFile) -> Result<Pooling, String> {
    let arch = file.str("general.architecture").unwrap_or("");
    check_pooling(arch, file.u64(&format!("{arch}.pooling_type")), file.bool(&format!("{arch}.attention.causal")))
}

/// Wie [`pooling_of`], aber aus dem GGUF-Kopf, ohne das Modell zu laden.
pub fn pooling_from_header(h: &llmc_gguf::GgufHeader) -> Result<Pooling, String> {
    let arch = h.metadata.get("general.architecture").and_then(llmc_gguf::Value::as_str).unwrap_or("");
    let pooling = h.metadata.get(&format!("{arch}.pooling_type")).and_then(llmc_gguf::Value::as_u64);
    let causal = match h.metadata.get(&format!("{arch}.attention.causal")) {
        Some(llmc_gguf::Value::Bool(b)) => Some(*b),
        _ => None,
    };
    check_pooling(arch, pooling, causal)
}

fn check_pooling(arch: &str, pooling: Option<u64>, causal: Option<bool>) -> Result<Pooling, String> {
    if is_encoder_arch(arch) {
        return Err(encoder_reason(arch));
    }
    let Some(v) = pooling else {
        return Err(format!(
            "kein Embedding-Modell: {arch}.pooling_type fehlt in der Datei (Chat-Modelle liefern keine Embeddings)"
        ));
    };
    if causal == Some(false) {
        return Err("das Modell braucht bidirektionale Aufmerksamkeit; die eigene Engine rechnet nur kausal".into());
    }
    Pooling::from_gguf(v)
}

/// Fasst `hidden` (Zeilen zu je `dim` Werten, eine je Token) zu einem Vektor zusammen.
pub fn pool(hidden: &[f32], dim: usize, pooling: Pooling) -> Vec<f32> {
    assert!(dim > 0 && !hidden.is_empty() && hidden.len().is_multiple_of(dim), "Form der Zustände passt nicht");
    let n = hidden.len() / dim;
    match pooling {
        Pooling::Cls => hidden[..dim].to_vec(),
        Pooling::Last => hidden[(n - 1) * dim..].to_vec(),
        Pooling::Mean => {
            let mut sum = vec![0f64; dim];
            for row in hidden.chunks_exact(dim) {
                sum.iter_mut().zip(row).for_each(|(s, v)| *s += *v as f64);
            }
            sum.into_iter().map(|s| (s / n as f64) as f32).collect()
        }
    }
}

/// Teilt `v` durch seine euklidische Länge (wie llama.cpp, `embd_normalize = 2`).
/// Ein Nullvektor bleibt null.
pub fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let scale = if norm > 0.0 { (1.0 / norm) as f32 } else { 0.0 };
    v.iter_mut().for_each(|x| *x *= scale);
}

/// Ein fertiges Embedding.
#[derive(Debug, Clone)]
pub struct Embedding {
    /// L2-normierter Vektor.
    pub vector: Vec<f32>,
    /// Gerechnete Tokens (mit BOS/EOS).
    pub tokens: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 9.0];

    #[test]
    fn pooling_picks_the_right_rows() {
        assert_eq!(pool(&H, 2, Pooling::Cls), vec![1.0, 2.0]);
        assert_eq!(pool(&H, 2, Pooling::Last), vec![5.0, 9.0]);
        assert_eq!(pool(&H, 2, Pooling::Mean), vec![3.0, 5.0]);
        // Ein einziges Token: alle Arten gleich.
        for p in [Pooling::Cls, Pooling::Last, Pooling::Mean] {
            assert_eq!(pool(&H[..3], 3, p), vec![1.0, 2.0, 3.0]);
        }
    }

    #[test]
    fn normalization_gives_unit_length() {
        let mut v = vec![3.0, 4.0];
        l2_normalize(&mut v);
        assert_eq!(v, vec![0.6, 0.8]);
        let mut v: Vec<f32> = (1..=100).map(|i| i as f32 * 0.37 - 7.0).collect();
        let dir = v[10] / v[20];
        l2_normalize(&mut v);
        let len: f64 = v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        assert!((len - 1.0).abs() < 1e-6, "{len}");
        assert!((v[10] / v[20] - dir).abs() < 1e-6, "Richtung bleibt");
        let mut z = vec![0.0; 4];
        l2_normalize(&mut z);
        assert_eq!(z, vec![0.0; 4]);
    }

    #[test]
    fn pooling_types_from_metadata() {
        assert_eq!(Pooling::from_gguf(1), Ok(Pooling::Mean));
        assert_eq!(Pooling::from_gguf(2), Ok(Pooling::Cls));
        assert_eq!(Pooling::from_gguf(3), Ok(Pooling::Last));
        assert!(Pooling::from_gguf(0).unwrap_err().contains("none"));
        assert!(Pooling::from_gguf(4).unwrap_err().contains("Reranker"));
        assert!(Pooling::from_gguf(9).is_err());
    }
}
