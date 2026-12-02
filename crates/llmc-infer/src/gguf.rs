//! Eine GGUF-Datei vollständig öffnen: Metadaten samt Vokabular und die
//! Tensordaten als speicherabgebildete Bereiche (nichts wird kopiert).

// Eines der Module, in denen `unsafe` erlaubt ist (siehe AGENTS.md).
#![allow(unsafe_code)]

use crate::quant::{type_name, GgmlType};
use llmc_gguf::{GgufHeader, Value};
use memmap2::Mmap;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct TensorRef {
    pub name: String,
    pub ty: GgmlType,
    pub dims: Vec<usize>,
    file: usize,
    offset: usize,
    len: usize,
}

impl TensorRef {
    pub fn elements(&self) -> usize {
        self.dims.iter().product()
    }
}

pub struct GgufFile {
    maps: Vec<Mmap>,
    pub meta: BTreeMap<String, Value>,
    pub tensors: HashMap<String, TensorRef>,
    /// Tensoren mit einem Typ, den die Engine nicht kann (Name, Typ).
    pub unsupported: Vec<(String, String)>,
    pub paths: Vec<PathBuf>,
}

impl GgufFile {
    /// Öffnet eine Datei oder, bei `…-00001-of-0000N.gguf`, alle Teile.
    pub fn open(path: &Path) -> Result<Self, String> {
        let paths = split_parts(path);
        let mut out = GgufFile {
            maps: Vec::new(),
            meta: BTreeMap::new(),
            tensors: HashMap::new(),
            unsupported: Vec::new(),
            paths: paths.clone(),
        };
        for (i, p) in paths.iter().enumerate() {
            let f = std::fs::File::open(p).map_err(|e| format!("{} nicht lesbar: {e}", p.display()))?;
            // SAFETY: Die Datei wird nur gelesen. Wird sie während des Betriebs
            // von außen verändert, sind die Werte falsch, aber Rust-seitig bleibt
            // der Zugriff auf gültigen Speicher beschränkt (Länge ist fest).
            let map = unsafe { Mmap::map(&f) }.map_err(|e| format!("{} lässt sich nicht einblenden: {e}", p.display()))?;
            let header = llmc_gguf::parse_header_full(&map).map_err(|e| format!("{}: {e}", p.display()))?;
            out.add_part(i, &header, map.len())?;
            if i == 0 {
                out.meta = header.metadata;
            }
            out.maps.push(map);
        }
        Ok(out)
    }

    fn add_part(&mut self, file: usize, h: &GgufHeader, file_len: usize) -> Result<(), String> {
        let align = h.metadata.get("general.alignment").and_then(Value::as_u64).unwrap_or(32) as usize;
        let data_start = h.header_len.div_ceil(align) * align;
        for t in &h.tensors {
            let dims: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
            let ty = match GgmlType::from_id(t.ggml_type) {
                Ok(ty) => ty,
                Err(_) => {
                    self.unsupported.push((t.name.clone(), type_name(t.ggml_type)));
                    continue;
                }
            };
            let n: usize = dims.iter().product();
            if !n.is_multiple_of(ty.block_len()) {
                return Err(format!("Tensor {} passt nicht in Blöcke von {}", t.name, ty.name()));
            }
            let len = n / ty.block_len() * ty.block_bytes();
            let offset = data_start + t.offset as usize;
            if offset + len > file_len {
                return Err(format!("Tensor {} reicht über das Dateiende hinaus (Datei unvollständig?)", t.name));
            }
            self.tensors.insert(t.name.clone(), TensorRef { name: t.name.clone(), ty, dims, file, offset, len });
        }
        Ok(())
    }

    pub fn data(&self, t: &TensorRef) -> &[u8] {
        &self.maps[t.file][t.offset..t.offset + t.len]
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta.get(key)
    }

    pub fn u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(Value::as_u64)
    }

    pub fn f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(Value::as_f64)
    }

    pub fn str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }

    pub fn bool(&self, key: &str) -> Option<bool> {
        match self.get(key) {
            Some(Value::Bool(b)) => Some(*b),
            _ => None,
        }
    }

    pub fn strings(&self, key: &str) -> Option<&[String]> {
        match self.get(key) {
            Some(Value::Array(a)) => a.strings.as_deref(),
            _ => None,
        }
    }

    pub fn numbers(&self, key: &str) -> Option<&[f64]> {
        match self.get(key) {
            Some(Value::Array(a)) => a.numbers.as_deref(),
            _ => None,
        }
    }

    /// Zahl oder Array von Zahlen (je Schicht verschieden).
    pub fn per_layer(&self, key: &str, layers: usize) -> Option<Vec<usize>> {
        match self.get(key)? {
            Value::Array(a) => {
                let n = a.numbers.as_ref()?;
                (n.len() == layers).then(|| n.iter().map(|&v| v as usize).collect())
            }
            v => v.as_u64().map(|v| vec![v as usize; layers]),
        }
    }

    /// Bytes aller Tensoren zusammen (für die Speicheranzeige).
    pub fn weight_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.len as u64).sum()
    }
}

/// Bei geteilten Dateien alle Teile in Reihenfolge, sonst nur die Datei selbst.
fn split_parts(path: &Path) -> Vec<PathBuf> {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let parsed = name
        .strip_suffix(".gguf")
        .and_then(|s| s.rsplit_once("-of-"))
        .and_then(|(rest, total)| Some((rest.strip_suffix("-00001")?, total, total.parse::<u32>().ok()?)));
    match parsed {
        Some((base, total, n)) if n > 1 => {
            (1..=n).map(|i| path.with_file_name(format!("{base}-{i:05}-of-{total}.gguf"))).collect()
        }
        _ => vec![path.to_path_buf()],
    }
}
