//! Lokale GGUF-Dateien finden: eigener Modellordner und mitgenutzte Ordner
//! (z. B. der von LM Studio), ohne etwas zu kopieren.

use crate::{ModelEntry, ModelState};
use llmc_core::{paths, Fact};
use std::path::{Path, PathBuf};

/// Ist das der erste Teil (oder eine ungeteilte Datei)? Projektoren zählen nicht.
fn is_primary_gguf(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if !lower.ends_with(".gguf") || lower.contains("mmproj") || lower.contains("imatrix") || lower.starts_with("mtp-") {
        return false;
    }
    match lower.strip_suffix(".gguf").and_then(|s| s.rsplit_once("-of-")) {
        Some((rest, _)) => rest.ends_with("-00001"),
        None => true,
    }
}

fn scan(dir: &Path, depth: u32, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() && depth < 5 {
            scan(&p, depth + 1, out);
        } else if is_primary_gguf(&e.file_name().to_string_lossy()) {
            out.push(p);
        }
    }
}

/// Größe aller Teile einer geteilten Datei zusammen.
pub fn gguf_total_size(path: &Path) -> u64 {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let single = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let Some((rest, total)) = name.strip_suffix(".gguf").and_then(|s| s.rsplit_once("-of-")) else {
        return single;
    };
    let Some(base) = rest.strip_suffix("-00001") else { return single };
    let Ok(n) = total.parse::<u32>() else { return single };
    (1..=n)
        .map(|i| {
            let p = path.with_file_name(format!("{base}-{i:05}-of-{total}.gguf"));
            std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
        })
        .sum()
}

/// Alle lokalen Modelle (eigener Ordner zuerst, dann mitgenutzte Ordner).
pub fn local_models(backend: &'static str) -> Vec<ModelEntry> {
    let mut files = Vec::new();
    scan(&paths::models_dir(), 0, &mut files);
    for (_, dir) in paths::foreign_model_dirs() {
        scan(&dir, 0, &mut files);
    }
    let mut seen = std::collections::HashSet::new();
    files
        .into_iter()
        .filter_map(|path| {
            let stem = path.file_stem()?.to_string_lossy().into_owned();
            let id = match stem.rsplit_once("-00001-of-") {
                Some((base, _)) => base.to_string(),
                None => stem,
            };
            if !seen.insert(id.to_ascii_lowercase()) {
                return None;
            }
            Some(entry_from_file(backend, id, path))
        })
        .collect()
}

fn entry_from_file(backend: &'static str, id: String, path: PathBuf) -> ModelEntry {
    let size = gguf_total_size(&path);
    let header = llmc_gguf::read_header_from_file(&path).ok().and_then(Result::ok);
    let (arch, params, quant, ctx) = match header.as_ref().map(|h| h.summary()) {
        Some(s) => (
            s.architecture,
            match (s.size_label.get(), s.parameters.get()) {
                (Some(l), _) => Fact::known(l.clone()),
                (None, Some(p)) => Fact::known(format!("{:.1}B", *p as f64 / 1e9)),
                _ => Fact::unknown("Parameterzahl nicht ermittelbar"),
            },
            // Neue Quantisierungstypen kennt die Tabelle evtl. noch nicht:
            // dann aus dem Dateinamen, als solcher gekennzeichnet.
            match (s.quantization.is_known(), llmc_gguf::quant_from_filename(&id)) {
                (false, Some(q)) => Fact::known_with_note(q, "aus dem Dateinamen"),
                _ => s.quantization,
            },
            s.context_length,
        ),
        None => {
            let n = "GGUF-Kopf nicht lesbar";
            (Fact::unknown(n), Fact::unknown(n), Fact::from_option(llmc_gguf::quant_from_filename(&id), n), Fact::unknown(n))
        }
    };
    // Denkschritte: an der Chat-Vorlage erkennbar (`<think>`).
    let template = header.as_ref().and_then(|h| h.metadata.get("tokenizer.chat_template")).and_then(llmc_gguf::Value::as_str);
    let thinking = match template {
        Some(t) if t.contains("<think>") || t.contains("enable_thinking") => Fact::known_with_note(true, "laut Chat-Vorlage"),
        Some(_) => Fact::known_with_note(false, "laut Chat-Vorlage"),
        None => Fact::unsupported("keine Chat-Vorlage in der Datei"),
    };
    // Tools: Die eigene Engine kann sie nur, wenn sie das Format der Vorlage
    // kennt; llama-server rechnet jede Vorlage, die Tools vorsieht.
    let tools = match (backend, template) {
        (_, None) => Fact::unsupported("keine Chat-Vorlage in der Datei"),
        ("llmcraft", Some(t)) => match llmc_infer::ChatTemplate::detect(Some(t), |_| false).tool_format {
            Some(_) => Fact::known_with_note(true, "laut Chat-Vorlage"),
            None if t.contains("tools") => {
                Fact::known_with_note(false, "die Vorlage kennt Tools, die eigene Engine ihr Format aber noch nicht")
            }
            None => Fact::known_with_note(false, "laut Chat-Vorlage"),
        },
        (_, Some(t)) => Fact::known_with_note(t.contains("tools"), "laut Chat-Vorlage"),
    };
    let embedding = match header.as_ref() {
        Some(h) => Fact::known_with_note(is_embedding_model(h), "laut GGUF-Kopf"),
        None => Fact::unknown("GGUF-Kopf nicht lesbar"),
    };
    // Die eigene Engine sagt vorab, ob sie das Modell rechnen kann.
    let arch = match (backend, header.as_ref().map(llmc_infer::check_support)) {
        ("llmcraft", Some(Err(why))) => match arch.value.clone() {
            Some(a) => Fact::known_with_note(a, format!("nicht nutzbar: {why}")),
            None => Fact::unknown(format!("nicht nutzbar: {why}")),
        },
        _ => arch,
    };
    ModelEntry {
        backend,
        id,
        state: ModelState::NotLoaded,
        architecture: arch,
        parameter_size: params,
        quantization: quant,
        disk_bytes: Fact::known(size),
        vram_bytes: Fact::unknown("nicht geladen"),
        context_length: ctx,
        pinned: Fact::unsupported("dieses Backend kennt kein Anheften"),
        keep_alive_remaining_s: Fact::unsupported("dieses Backend kennt keine Haltedauer"),
        thinking,
        tools,
        embedding,
        path: Some(path),
    }
}

/// Embedding-Modell: Encoder-Architektur (BERT …) oder ein `pooling_type` in den Metadaten.
fn is_embedding_model(h: &llmc_gguf::GgufHeader) -> bool {
    let arch = h.metadata.get("general.architecture").and_then(llmc_gguf::Value::as_str).unwrap_or("");
    llmc_infer::embed::is_encoder_arch(arch) || h.metadata.contains_key(&format!("{arch}.pooling_type"))
}

#[cfg(test)]
mod tests {
    use super::is_primary_gguf;

    #[test]
    fn picks_first_part_and_skips_projectors() {
        assert!(is_primary_gguf("model-Q4_K_M.gguf"));
        assert!(is_primary_gguf("model-Q8_0-00001-of-00003.gguf"));
        assert!(!is_primary_gguf("model-Q8_0-00002-of-00003.gguf"));
        assert!(!is_primary_gguf("mmproj-model-f16.gguf"));
        assert!(!is_primary_gguf("readme.md"));
    }
}
