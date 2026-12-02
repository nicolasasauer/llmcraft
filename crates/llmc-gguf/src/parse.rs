//! Parser für den Kopf einer GGUF-Datei (Metadaten und Tensorliste).
//!
//! Gelesen wird aus einem Byte-Präfix. Reicht es nicht, meldet der Parser
//! [`GgufError::NeedMore`]; so lässt sich der Kopf auch per HTTP-Range-Anfrage
//! einer entfernten Datei lesen, ohne sie herunterzuladen.

use serde::Serialize;
use std::collections::BTreeMap;
use thiserror::Error;

const MAGIC: &[u8; 4] = b"GGUF";
/// Arrays bis zu dieser Länge werden mit Werten behalten, längere nur gezählt
/// (die Tokenliste hat oft >100 000 Einträge).
const KEEP_ARRAY_MAX: u64 = 4096;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("keine GGUF-Datei (Kennung fehlt)")]
    NotGguf,
    #[error("GGUF-Version {0} wird nicht unterstützt")]
    UnsupportedVersion(u32),
    #[error("Kopf unvollständig: mindestens {0} Bytes nötig")]
    NeedMore(usize),
    #[error("defekter GGUF-Kopf: {0}")]
    Corrupt(String),
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum Value {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Array(ArrayValue),
}

#[derive(Debug, Clone, Serialize)]
pub struct ArrayValue {
    pub len: u64,
    /// Nur bei kurzen Zahlen-Arrays gefüllt.
    pub numbers: Option<Vec<f64>>,
    /// Nur bei kurzen String-Arrays gefüllt.
    pub strings: Option<Vec<String>>,
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::Uint(v) => Some(v),
            Value::Int(v) if v >= 0 => Some(v as u64),
            Value::Float(v) if v >= 0.0 && v.fract() == 0.0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::Uint(v) => Some(v as f64),
            Value::Int(v) => Some(v as f64),
            Value::Float(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

impl TensorInfo {
    pub fn elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct GgufHeader {
    pub version: u32,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    /// Länge des gelesenen Kopfes in Bytes.
    pub header_len: usize,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
    /// Arrays bis zu dieser Länge werden mit Werten behalten.
    keep_max: u64,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self.pos.checked_add(n).ok_or_else(|| GgufError::Corrupt("Länge läuft über".into()))?;
        if end > self.buf.len() {
            // Etwas Luft dazugeben, damit der Aufrufer nicht in Mini-Schritten nachlädt.
            return Err(GgufError::NeedMore(end));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    /// Genau `N` Bytes als Feld.
    fn array<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(u8::from_le_bytes(self.array()?))
    }
    fn u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn len(&mut self, what: &str) -> Result<usize, GgufError> {
        let n = self.u64()?;
        usize::try_from(n)
            .ok()
            .filter(|&n| n < (1 << 40))
            .ok_or_else(|| GgufError::Corrupt(format!("unplausible Länge {n} bei {what}")))
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let n = self.len("String")?;
        let bytes = self.take(n)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn skip_string(&mut self) -> Result<(), GgufError> {
        let n = self.len("String")?;
        self.take(n)?;
        Ok(())
    }

    fn scalar(&mut self, ty: u32) -> Result<Value, GgufError> {
        Ok(match ty {
            0 => Value::Uint(self.u8()? as u64),
            1 => Value::Int(self.u8()? as i8 as i64),
            2 => Value::Uint(self.u16()? as u64),
            3 => Value::Int(self.u16()? as i16 as i64),
            4 => Value::Uint(self.u32()? as u64),
            5 => Value::Int(self.u32()? as i32 as i64),
            6 => Value::Float(f32::from_le_bytes(self.array()?) as f64),
            7 => Value::Bool(self.u8()? != 0),
            8 => Value::Str(self.string()?),
            10 => Value::Uint(self.u64()?),
            11 => Value::Int(self.u64()? as i64),
            12 => Value::Float(f64::from_le_bytes(self.array()?)),
            other => return Err(GgufError::Corrupt(format!("unbekannter Werttyp {other}"))),
        })
    }

    fn value(&mut self, ty: u32) -> Result<Value, GgufError> {
        if ty != 9 {
            return self.scalar(ty);
        }
        let elem = self.u32()?;
        let len = self.u64()?;
        if elem == 9 {
            return Err(GgufError::Corrupt("verschachtelte Arrays werden nicht unterstützt".into()));
        }
        let keep = len <= self.keep_max;
        let mut numbers = Vec::new();
        let mut strings = Vec::new();
        for _ in 0..len {
            if elem == 8 {
                if keep {
                    strings.push(self.string()?);
                } else {
                    self.skip_string()?;
                }
            } else {
                let size = scalar_size(elem)
                    .ok_or_else(|| GgufError::Corrupt(format!("unbekannter Array-Typ {elem}")))?;
                if keep {
                    numbers.push(self.scalar(elem)?.as_f64().unwrap_or(0.0));
                } else {
                    // Großes Zahlen-Array am Stück überspringen.
                    let total = (size as u64)
                        .checked_mul(len)
                        .and_then(|t| usize::try_from(t).ok())
                        .ok_or_else(|| GgufError::Corrupt("Array zu groß".into()))?;
                    self.take(total)?;
                    break;
                }
            }
        }
        Ok(Value::Array(ArrayValue {
            len,
            numbers: (keep && elem != 8).then_some(numbers),
            strings: (keep && elem == 8).then_some(strings),
        }))
    }
}

fn scalar_size(ty: u32) -> Option<usize> {
    Some(match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        _ => return None,
    })
}

/// Liest den GGUF-Kopf aus `buf`. Bei zu kurzem Puffer: [`GgufError::NeedMore`].
pub fn parse_header(buf: &[u8]) -> Result<GgufHeader, GgufError> {
    parse(buf, KEEP_ARRAY_MAX)
}

/// Wie [`parse_header`], behält aber alle Arrays vollständig (Vokabular,
/// Merges, Scores). Für die Inferenz-Engine, die die ganze Datei geöffnet hat.
pub fn parse_header_full(buf: &[u8]) -> Result<GgufHeader, GgufError> {
    parse(buf, u64::MAX)
}

fn parse(buf: &[u8], keep_max: u64) -> Result<GgufHeader, GgufError> {
    let mut c = Cursor { buf, pos: 0, keep_max };
    if c.take(4)? != MAGIC {
        return Err(GgufError::NotGguf);
    }
    let version = c.u32()?;
    if !(2..=3).contains(&version) {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let n_tensors = c.u64()?;
    let n_kv = c.u64()?;
    if n_tensors > 1_000_000 || n_kv > 1_000_000 {
        return Err(GgufError::Corrupt("unplausible Anzahl von Einträgen".into()));
    }

    let mut metadata = BTreeMap::new();
    for _ in 0..n_kv {
        let key = c.string()?;
        let ty = c.u32()?;
        let v = c.value(ty)?;
        metadata.insert(key, v);
    }

    let mut tensors = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = c.string()?;
        let n_dims = c.u32()?;
        if n_dims > 8 {
            return Err(GgufError::Corrupt(format!("Tensor {name} hat {n_dims} Dimensionen")));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(c.u64()?);
        }
        let ggml_type = c.u32()?;
        let offset = c.u64()?;
        tensors.push(TensorInfo { name, dims, ggml_type, offset });
    }

    Ok(GgufHeader { version, metadata, tensors, header_len: c.pos })
}

/// Liest den Kopf einer lokalen Datei. Lädt schrittweise nach, statt die ganze
/// (oft viele GB große) Datei einzulesen.
pub fn read_header_from_file(path: &std::path::Path) -> std::io::Result<Result<GgufHeader, GgufError>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut buf = Vec::new();
    let mut want = 4 * 1024 * 1024;
    loop {
        if buf.len() < want {
            let mut chunk = vec![0u8; want - buf.len()];
            let n = read_fill(&mut f, &mut chunk)?;
            chunk.truncate(n);
            let eof = n == 0;
            buf.extend_from_slice(&chunk);
            match parse_header(&buf) {
                Err(GgufError::NeedMore(need)) if !eof => {
                    want = need.max(buf.len() * 2);
                    continue;
                }
                r => return Ok(r),
            }
        }
        return Ok(parse_header(&buf));
    }

    fn read_fill(f: &mut std::fs::File, buf: &mut [u8]) -> std::io::Result<usize> {
        let mut total = 0;
        while total < buf.len() {
            let n = f.read(&mut buf[total..])?;
            if n == 0 {
                break;
            }
            total += n;
        }
        Ok(total)
    }
}
