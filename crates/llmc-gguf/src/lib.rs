//! GGUF lesen und daraus ableiten, was für Auswahl und Hardware-Check zählt.

mod parse;

pub use parse::*;

use llmc_core::Fact;
use serde::{Deserialize, Serialize};

/// Datentyp des KV-Caches (bestimmt die Bytes pro Wert).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum KvType {
    #[default]
    F16,
    Q8_0,
    Q4_0,
}

impl KvType {
    /// Bytes pro Wert, Blockkopf eingerechnet (Q8_0: 34 B je 32 Werte, Q4_0: 18 B je 32).
    pub fn bytes_per_value(self) -> f64 {
        match self {
            KvType::F16 => 2.0,
            KvType::Q8_0 => 34.0 / 32.0,
            KvType::Q4_0 => 18.0 / 32.0,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Some(KvType::F16),
            "q8_0" | "q8" => Some(KvType::Q8_0),
            "q4_0" | "q4" => Some(KvType::Q4_0),
            _ => None,
        }
    }
}

/// Was ein Mensch (oder Agent) über ein GGUF-Modell wissen will.
#[derive(Debug, Clone, Serialize)]
pub struct ModelSummary {
    pub name: Fact<String>,
    pub architecture: Fact<String>,
    pub size_label: Fact<String>,
    pub parameters: Fact<u64>,
    pub quantization: Fact<String>,
    pub context_length: Fact<u64>,
    pub layers: Fact<u64>,
    pub embedding_length: Fact<u64>,
    pub head_count: Fact<u64>,
    pub head_count_kv: Fact<u64>,
    pub expert_count: Fact<u64>,
    pub expert_used_count: Fact<u64>,
    /// KV-Cache-Bytes pro Token Kontext bei F16.
    pub kv_bytes_per_token_f16: Fact<f64>,
    pub has_chat_template: bool,
    pub split_count: u64,
    pub license: Fact<String>,
}

impl ModelSummary {
    /// KV-Cache pro Token für einen bestimmten Cache-Typ.
    pub fn kv_bytes_per_token(&self, kv: KvType) -> Fact<f64> {
        self.kv_bytes_per_token_f16.clone().map(|b| b / 2.0 * kv.bytes_per_value())
    }
}

impl GgufHeader {
    fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    fn arch_u64(&self, arch: &str, key: &str) -> Option<u64> {
        self.get(&format!("{arch}.{key}")).and_then(Value::as_u64)
    }

    fn str_fact(&self, key: &str) -> Fact<String> {
        Fact::from_option(
            self.get(key).and_then(Value::as_str).map(str::to_owned),
            format!("{key} fehlt in den Metadaten"),
        )
    }

    pub fn summary(&self) -> ModelSummary {
        let arch_opt = self.get("general.architecture").and_then(Value::as_str).map(str::to_owned);
        let arch = arch_opt.clone().unwrap_or_default();
        let architecture = Fact::from_option(arch_opt, "general.architecture fehlt");
        let a = |k: &str, what: &str| Fact::from_option(self.arch_u64(&arch, k), format!("{what} fehlt ({arch}.{k})"));

        let split_count = self.get("split.count").and_then(Value::as_u64).unwrap_or(1).max(1);
        let parameters = if self.tensors.is_empty() {
            Fact::unknown("keine Tensoren im Kopf")
        } else if split_count > 1 {
            // Jede Teildatei listet nur ihre eigenen Tensoren.
            Fact::unknown(format!("Modell ist auf {split_count} Dateien verteilt; Zählung nur über alle Teile möglich"))
        } else {
            Fact::known(self.tensors.iter().map(TensorInfo::elements).sum())
        };

        let quantization = match self.get("general.file_type").and_then(Value::as_u64) {
            Some(ft) => match file_type_name(ft) {
                Some(n) => Fact::known(n.to_string()),
                None => Fact::unknown(format!("unbekannter file_type {ft}")),
            },
            None => Fact::unknown("general.file_type fehlt"),
        };

        let head_count_kv = self.head_count_kv_scalar(&arch);

        ModelSummary {
            name: self.str_fact("general.name"),
            architecture,
            size_label: self.str_fact("general.size_label"),
            parameters,
            quantization,
            context_length: a("context_length", "Kontextlänge"),
            layers: a("block_count", "Schichtzahl"),
            embedding_length: a("embedding_length", "Embedding-Breite"),
            head_count: a("attention.head_count", "Kopfzahl"),
            head_count_kv,
            expert_count: Fact::from_option(self.arch_u64(&arch, "expert_count"), "kein MoE-Modell"),
            expert_used_count: Fact::from_option(self.arch_u64(&arch, "expert_used_count"), "kein MoE-Modell"),
            kv_bytes_per_token_f16: self.kv_per_token_f16(&arch),
            has_chat_template: self.get("tokenizer.chat_template").is_some(),
            split_count,
            license: self.str_fact("general.license"),
        }
    }

    fn head_count_kv_scalar(&self, arch: &str) -> Fact<u64> {
        let key = format!("{arch}.attention.head_count_kv");
        match self.get(&key) {
            Some(Value::Array(arr)) => match &arr.numbers {
                Some(n) if !n.is_empty() => {
                    let max = n.iter().cloned().fold(0.0, f64::max) as u64;
                    Fact::known_with_note(max, "je Schicht verschieden; größter Wert")
                }
                _ => Fact::unknown("KV-Köpfe als Array ohne Werte"),
            },
            Some(v) => Fact::from_option(v.as_u64(), "KV-Kopfzahl nicht lesbar"),
            // Ohne Angabe gilt in llama.cpp: so viele KV-Köpfe wie Köpfe (MHA).
            None => match self.arch_u64(arch, "attention.head_count") {
                Some(h) => Fact::known_with_note(h, "nicht angegeben, gleich der Kopfzahl angenommen"),
                None => Fact::unknown(format!("{key} fehlt")),
            },
        }
    }

    /// KV-Cache pro Token bei F16: Σ über Schichten von KV-Köpfen × (K-Breite + V-Breite) × 2 Bytes.
    fn kv_per_token_f16(&self, arch: &str) -> Fact<f64> {
        if self.arch_u64(arch, "attention.kv_lora_rank").is_some() {
            return Fact::unsupported("MLA-Architektur (komprimierter KV-Cache); Schätzung noch nicht umgesetzt");
        }
        let Some(layers) = self.arch_u64(arch, "block_count") else {
            return Fact::unknown("Schichtzahl fehlt");
        };
        let Some(heads) = self.arch_u64(arch, "attention.head_count") else {
            return Fact::unknown("Kopfzahl fehlt");
        };
        if heads == 0 {
            return Fact::unknown("Kopfzahl ist 0");
        }
        let embd = self.arch_u64(arch, "embedding_length");
        let k_len = self.arch_u64(arch, "attention.key_length").or(embd.map(|e| e / heads));
        let v_len = self.arch_u64(arch, "attention.value_length").or(k_len);
        let (Some(k_len), Some(v_len)) = (k_len, v_len) else {
            return Fact::unknown("Kopfbreite nicht ermittelbar");
        };

        let kv_heads_per_layer: Vec<u64> = match self.get(&format!("{arch}.attention.head_count_kv")) {
            Some(Value::Array(arr)) => match &arr.numbers {
                Some(n) => n.iter().map(|&v| v as u64).collect(),
                None => return Fact::unknown("KV-Köpfe je Schicht nicht lesbar"),
            },
            Some(v) => match v.as_u64() {
                Some(h) => vec![h; layers as usize],
                None => return Fact::unknown("KV-Kopfzahl nicht lesbar"),
            },
            None => vec![heads; layers as usize],
        };

        // Hybridmodelle (Mamba/SSM-Schichten) halten nur in den Attention-Schichten
        // einen KV-Cache. Ohne sichere Zuordnung rechnen wir alle Schichten als
        // Attention-Schichten und kennzeichnen das Ergebnis als Obergrenze.
        let mut kv_heads = kv_heads_per_layer;
        let mut notes = Vec::new();
        if let Some(interval) = self.arch_u64(arch, "full_attention_interval").filter(|&i| i > 1) {
            for (i, h) in kv_heads.iter_mut().enumerate() {
                if (i as u64 + 1) % interval != 0 {
                    *h = 0;
                }
            }
            notes.push(format!("nur jede {interval}. Schicht mit Attention"));
        } else if self.metadata.keys().any(|k| k.starts_with(&format!("{arch}.ssm."))) {
            notes.push("Hybridmodell mit SSM-Schichten: Obergrenze".to_string());
        }
        if self.arch_u64(arch, "attention.sliding_window").is_some() {
            notes.push("Sliding-Window-Schichten: Obergrenze".to_string());
        }

        let per_token: f64 = kv_heads.iter().map(|&h| (h * (k_len + v_len)) as f64 * 2.0).sum();
        if notes.is_empty() {
            Fact::known(per_token)
        } else {
            Fact::known_with_note(per_token, notes.join("; "))
        }
    }
}

/// Name des Quantisierungstyps aus `general.file_type` (llama_ftype).
pub fn file_type_name(ft: u64) -> Option<&'static str> {
    Some(match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4_MOE",
        _ => return None,
    })
}

/// Quantisierung aus einem Dateinamen raten (`…-Q4_K_M.gguf`). Nur für Listen
/// von Hugging Face, bevor der Kopf gelesen ist.
pub fn quant_from_filename(name: &str) -> Option<String> {
    let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let stem = file.strip_suffix(".gguf").or_else(|| file.strip_suffix(".GGUF")).unwrap_or(file);
    let upper = stem.to_ascii_uppercase();
    // `-` und `.` trennen Namensteile; `_` gehört zur Quantisierung (Q4_K_M).
    let tokens: Vec<&str> = upper.split(['-', '.']).collect();
    let pos = tokens.iter().rposition(|t| is_quant_token(t))?;
    let q = tokens[pos];
    // Dynamische Quantisierungen von unsloth tragen das Präfix `UD-`.
    if pos > 0 && tokens[pos - 1] == "UD" {
        Some(format!("UD-{q}"))
    } else {
        Some(q.to_string())
    }
}

/// `Q4_K_M`, `IQ2_XXS`, `Q8_0`, `TQ1_0`, `BF16`, `F16`, `F32`, `MXFP4`, `MXFP4_MOE` …
fn is_quant_token(t: &str) -> bool {
    if matches!(t, "BF16" | "F16" | "F32" | "MXFP4" | "MXFP4_MOE") {
        return true;
    }
    let rest = t.strip_prefix("IQ").or_else(|| t.strip_prefix("TQ")).or_else(|| t.strip_prefix('Q'));
    let Some(rest) = rest else { return false };
    let mut parts = rest.split('_');
    let bits = parts.next().unwrap_or("");
    if bits.is_empty() || bits.len() > 2 || !bits.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    // Ohne Zusatz (`Q4`) ist es eher ein Name als eine Quantisierung.
    let suffix: Vec<&str> = parts.collect();
    !suffix.is_empty() && suffix.iter().all(|p| !p.is_empty() && p.len() <= 3 && p.chars().all(|c| c.is_ascii_alphanumeric()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Baut einen minimalen GGUF-Kopf für Tests.
    fn build(kvs: &[(&str, u32, Vec<u8>)], tensors: &[(&str, &[u64])]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, ty, v) in kvs {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(v);
        }
        for (name, dims) in tensors {
            b.extend_from_slice(&(name.len() as u64).to_le_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in *dims {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&0u32.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
        }
        b
    }

    fn s(v: &str) -> (u32, Vec<u8>) {
        let mut b = (v.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(v.as_bytes());
        (8, b)
    }
    fn u32v(v: u32) -> (u32, Vec<u8>) {
        (4, v.to_le_bytes().to_vec())
    }

    fn llama8b() -> Vec<u8> {
        let kv = |k: &'static str, (t, v): (u32, Vec<u8>)| (k, t, v);
        build(
            &[
                kv("general.architecture", s("llama")),
                kv("general.name", s("Test 8B")),
                kv("general.file_type", u32v(15)),
                kv("llama.block_count", u32v(32)),
                kv("llama.context_length", u32v(131072)),
                kv("llama.embedding_length", u32v(4096)),
                kv("llama.attention.head_count", u32v(32)),
                kv("llama.attention.head_count_kv", u32v(8)),
            ],
            &[("token_embd.weight", &[4096, 128256]), ("output.weight", &[4096, 10])],
        )
    }

    #[test]
    fn reads_llama_like_header() {
        let h = parse_header(&llama8b()).unwrap();
        let s = h.summary();
        assert_eq!(s.architecture.get().unwrap(), "llama");
        assert_eq!(s.quantization.get().unwrap(), "Q4_K_M");
        assert_eq!(*s.layers.get().unwrap(), 32);
        assert_eq!(*s.parameters.get().unwrap(), 4096 * 128256 + 4096 * 10);
        // 2 × 32 Schichten × 8 KV-Köpfe × 128 Kopfbreite × 2 Bytes = 131072 B pro Token.
        assert_eq!(*s.kv_bytes_per_token_f16.get().unwrap(), 131072.0);
        // Bei 8192 Tokens: 1 GiB.
        assert_eq!(s.kv_bytes_per_token_f16.get().unwrap() * 8192.0, (1u64 << 30) as f64);
        assert_eq!(*s.kv_bytes_per_token(KvType::Q8_0).get().unwrap(), 131072.0 / 2.0 * 34.0 / 32.0);
    }

    #[test]
    fn short_buffer_asks_for_more() {
        let full = llama8b();
        match parse_header(&full[..full.len() - 5]) {
            Err(GgufError::NeedMore(n)) => assert!(n > full.len() - 5),
            other => panic!("erwartet NeedMore, war {other:?}"),
        }
    }

    #[test]
    fn rejects_non_gguf() {
        assert!(matches!(parse_header(b"PK\x03\x04aaaaaaaaaaaaaaaaaaaaaaa"), Err(GgufError::NotGguf)));
    }

    #[test]
    fn guesses_quant_from_filename() {
        assert_eq!(quant_from_filename("Qwen2.5-7B-Instruct-Q4_K_M.gguf").as_deref(), Some("Q4_K_M"));
        assert_eq!(quant_from_filename("model-q8_0.gguf").as_deref(), Some("Q8_0"));
        assert_eq!(quant_from_filename("Qwen3-8B-UD-Q4_K_XL.gguf").as_deref(), Some("UD-Q4_K_XL"));
        assert_eq!(quant_from_filename("model-IQ4_XS-00001-of-00002.gguf").as_deref(), Some("IQ4_XS"));
        assert_eq!(quant_from_filename("Bonsai-27B-Q1_0.gguf").as_deref(), Some("Q1_0"));
        assert_eq!(quant_from_filename("Qwen3.8-27B-UD-Q2_K_XL.gguf").as_deref(), Some("UD-Q2_K_XL"));
        assert_eq!(quant_from_filename("Qwen3.8-27B-UD-Q8_K_L.gguf").as_deref(), Some("UD-Q8_K_L"));
        assert_eq!(quant_from_filename("nomic-embed-text-v1.5.Q8_0.gguf").as_deref(), Some("Q8_0"));
        assert_eq!(quant_from_filename("gpt-oss-20b-MXFP4.gguf").as_deref(), Some("MXFP4"));
        assert_eq!(quant_from_filename("Qwen3-8B-BF16-00001-of-00002.gguf").as_deref(), Some("BF16"));
        assert_eq!(quant_from_filename("readme.md"), None);
    }
}
