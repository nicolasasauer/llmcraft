//! Hugging Face als Modellquelle.
//!
//! * Suche nach GGUF-Repos
//! * Dateiliste eines Repos, gruppiert nach Quantisierung (auch geteilte Dateien)
//! * GGUF-Kopf einer entfernten Datei per HTTP-Range lesen, ohne Download
//! * Fortsetzbarer Download mit SHA-256-Prüfung
//!
//! Für geschützte Repos wird `HF_TOKEN` als Bearer-Token mitgeschickt.

use futures_util::StreamExt;
use llmc_gguf::{parse_header, quant_from_filename, GgufError, GgufHeader};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use thiserror::Error;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const BASE: &str = "https://huggingface.co";
/// Obergrenze für das Lesen eines entfernten Kopfes (Tokenizer können groß sein).
const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum HubError {
    #[error("Netzwerk: {0}")]
    Http(#[from] reqwest::Error),
    #[error("Hugging Face antwortet {status} für {url}{hint}")]
    Status { status: u16, url: String, hint: String },
    #[error("Datei: {0}")]
    Io(#[from] std::io::Error),
    #[error("GGUF: {0}")]
    Gguf(#[from] GgufError),
    #[error("Prüfsumme stimmt nicht: erwartet {expected}, erhalten {actual}")]
    Checksum { expected: String, actual: String },
    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, HubError>;

#[derive(Clone)]
pub struct Hub {
    http: reqwest::Client,
    token: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepoHit {
    pub id: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
    #[serde(rename = "lastModified", default)]
    pub last_modified: Option<String>,
    #[serde(default)]
    pub gated: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct TreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    #[serde(default)]
    size: u64,
    lfs: Option<Lfs>,
}

#[derive(Debug, Deserialize)]
struct Lfs {
    oid: String,
    size: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RemoteFile {
    pub path: String,
    pub size: u64,
    /// SHA-256 aus den LFS-Metadaten.
    pub sha256: Option<String>,
}

/// Eine wählbare Variante: eine Datei oder die Teile einer geteilten Datei.
#[derive(Debug, Clone, Serialize)]
pub struct Variant {
    pub repo: String,
    pub quant: Option<String>,
    pub files: Vec<RemoteFile>,
    /// Hilfsdatei statt eigenständigem Modell: Bild-Projektor (mmproj),
    /// imatrix-Daten oder MTP-Kopf. Enthält dann die Bezeichnung.
    pub auxiliary: Option<String>,
}

impl Variant {
    pub fn total_size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
    pub fn display_name(&self) -> &str {
        &self.files[0].path
    }
}

impl Hub {
    /// Mit dem Token aus der Umgebungsvariable `HF_TOKEN`, falls gesetzt.
    pub fn new() -> Self {
        Self::with_token(std::env::var("HF_TOKEN").ok())
    }

    /// Mit diesem Token (z. B. aus dem Schlüsselbund); `None` oder leer: ohne.
    pub fn with_token(token: Option<String>) -> Self {
        let http = reqwest::Client::builder()
            .user_agent(concat!("llmcraft/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(std::time::Duration::from_secs(15))
            .build()
            .unwrap_or_default();
        let token = token.map(|t| t.trim().to_string()).filter(|t| !t.is_empty());
        Self { http, token }
    }

    fn get(&self, url: &str) -> reqwest::RequestBuilder {
        let r = self.http.get(url);
        match &self.token {
            Some(t) => r.bearer_auth(t),
            None => r,
        }
    }

    async fn check(&self, resp: reqwest::Response) -> Result<reqwest::Response> {
        let status = resp.status();
        if status.is_success() {
            return Ok(resp);
        }
        let hint = match status.as_u16() {
            401 | 403 if self.token.is_none() => {
                " – das Repo ist evtl. geschützt: Zugang auf huggingface.co freischalten und HF_TOKEN setzen".into()
            }
            401 | 403 => " – HF_TOKEN hat keinen Zugriff auf dieses Repo".into(),
            404 => " – Repo oder Datei gibt es nicht".into(),
            _ => String::new(),
        };
        Err(HubError::Status { status: status.as_u16(), url: resp.url().to_string(), hint })
    }

    /// GGUF-Repos suchen, nach Downloads sortiert.
    pub async fn search(&self, query: &str, limit: u32) -> Result<Vec<RepoHit>> {
        let url = format!("{BASE}/api/models");
        let resp = self
            .get(&url)
            .query(&[
                ("search", query),
                ("filter", "gguf"),
                ("sort", "downloads"),
                ("direction", "-1"),
                ("limit", &limit.to_string()),
                ("expand[]", "downloads"),
                ("expand[]", "likes"),
                ("expand[]", "lastModified"),
                ("expand[]", "gated"),
            ])
            .send()
            .await?;
        Ok(self.check(resp).await?.json().await?)
    }

    /// Alle GGUF-Dateien eines Repos, gruppiert zu Varianten.
    pub async fn variants(&self, repo: &str) -> Result<Vec<Variant>> {
        validate_repo(repo)?;
        let url = format!("{BASE}/api/models/{repo}/tree/main?recursive=true");
        let resp = self.get(&url).send().await?;
        let entries: Vec<TreeEntry> = self.check(resp).await?.json().await?;
        let files = entries
            .into_iter()
            .filter(|e| e.kind == "file" && e.path.to_ascii_lowercase().ends_with(".gguf"))
            .map(|e| RemoteFile {
                size: e.lfs.as_ref().map(|l| l.size).unwrap_or(e.size),
                sha256: e.lfs.map(|l| l.oid),
                path: e.path,
            })
            .collect();
        Ok(group_variants(repo, files))
    }

    /// Kopf einer entfernten GGUF-Datei lesen: lädt nur so viele Bytes wie nötig.
    pub async fn remote_header(&self, repo: &str, path: &str) -> Result<GgufHeader> {
        let url = resolve_url(repo, path);
        let mut buf: Vec<u8> = Vec::new();
        let mut want = 2 * 1024 * 1024;
        loop {
            if buf.len() < want {
                let range = format!("bytes={}-{}", buf.len(), want - 1);
                let resp = self.get(&url).header(reqwest::header::RANGE, range).send().await?;
                let resp = self.check(resp).await?;
                let partial = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
                let bytes = resp.bytes().await?;
                if !partial {
                    // Server ignoriert Range: dann liegt alles ab Byte 0 vor.
                    buf.clear();
                }
                let got = bytes.len();
                buf.extend_from_slice(&bytes);
                if got == 0 {
                    return Ok(parse_header(&buf)?);
                }
            }
            match parse_header(&buf) {
                Err(GgufError::NeedMore(need)) => {
                    if need > MAX_HEADER_BYTES {
                        return Err(HubError::Other(format!(
                            "GGUF-Kopf größer als {} MiB – abgebrochen",
                            MAX_HEADER_BYTES / 1024 / 1024
                        )));
                    }
                    want = need.max(buf.len() * 2).min(MAX_HEADER_BYTES);
                }
                r => return Ok(r?),
            }
        }
    }

    /// Lädt eine Datei nach `dest`. Ein vorhandenes `dest.part` wird fortgesetzt.
    /// `progress(geladen, gesamt)` wird laufend aufgerufen.
    pub async fn download(
        &self,
        repo: &str,
        file: &RemoteFile,
        dest: &Path,
        mut progress: impl FnMut(u64, u64),
    ) -> Result<PathBuf> {
        if let Some(parent) = dest.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        if let Ok(meta) = tokio::fs::metadata(dest).await {
            if meta.len() == file.size {
                progress(file.size, file.size);
                return Ok(dest.to_path_buf());
            }
        }
        let part = part_path(dest);
        let mut have = tokio::fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);
        if have > file.size {
            tokio::fs::remove_file(&part).await?;
            have = 0;
        }

        if have < file.size {
            let url = resolve_url(repo, &file.path);
            let mut req = self.get(&url);
            if have > 0 {
                req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
            }
            let resp = self.check(req.send().await?).await?;
            let resumed = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
            let mut out = if resumed {
                tokio::fs::OpenOptions::new().append(true).open(&part).await?
            } else {
                have = 0;
                tokio::fs::File::create(&part).await?
            };
            progress(have, file.size);
            let mut stream = resp.bytes_stream();
            while let Some(chunk) = stream.next().await {
                let chunk = chunk?;
                out.write_all(&chunk).await?;
                have += chunk.len() as u64;
                progress(have, file.size);
            }
            out.flush().await?;
            drop(out);
        }

        if have != file.size {
            return Err(HubError::Other(format!(
                "Download unvollständig ({have} von {} Bytes) – erneut starten setzt fort",
                file.size
            )));
        }
        if let Some(expected) = &file.sha256 {
            let actual = sha256_file(&part).await?;
            if !actual.eq_ignore_ascii_case(expected) {
                tokio::fs::remove_file(&part).await?;
                return Err(HubError::Checksum { expected: expected.clone(), actual });
            }
        }
        tokio::fs::rename(&part, dest).await?;
        Ok(dest.to_path_buf())
    }
}

impl Default for Hub {
    fn default() -> Self {
        Self::new()
    }
}

/// Wählt aus den Varianten eines Repos: genaue Datei, gewünschte
/// Quantisierung oder Q4_K_M, sonst die größte Variante unter Q4_K_M-Größe.
pub fn pick_variant(variants: &[Variant], quant: Option<&str>, file: Option<&str>) -> std::result::Result<Variant, String> {
    let models: Vec<&Variant> = variants.iter().filter(|v| v.auxiliary.is_none()).collect();
    if models.is_empty() {
        return Err("das Repo enthält keine GGUF-Modelldateien".into());
    }
    if let Some(f) = file {
        return models
            .iter()
            .find(|v| v.files.iter().any(|x| x.path == f || x.path.rsplit('/').next() == Some(f)))
            .map(|v| (*v).clone())
            .ok_or_else(|| format!("Datei {f:?} nicht im Repo"));
    }
    let want = quant.unwrap_or("Q4_K_M").to_ascii_uppercase();
    if let Some(v) = models.iter().find(|v| v.quant.as_deref().map(str::to_ascii_uppercase).as_deref() == Some(&want)) {
        return Ok((*v).clone());
    }
    if quant.is_some() {
        let have: Vec<String> = models.iter().filter_map(|v| v.quant.clone()).collect();
        return Err(format!("keine Variante {want} im Repo; vorhanden: {}", have.join(", ")));
    }
    // Ohne Q4_K_M: die größte Variante, die nicht größer ist als ein Q4_K_M wäre
    // (≈ 60 % von Q8_0), sonst die kleinste.
    let limit = models.iter().find(|v| v.quant.as_deref() == Some("Q8_0")).map(|v| v.total_size() * 6 / 10);
    let pick = limit
        .and_then(|l| models.iter().filter(|v| v.total_size() <= l).max_by_key(|v| v.total_size()))
        .or_else(|| models.iter().min_by_key(|v| v.total_size()));
    pick.map(|v| (*v).clone()).ok_or_else(|| "das Repo enthält keine GGUF-Dateien".to_string())
}

/// Wohin eine Datei eines Repos geladen wird:
/// `<Modellordner>/huggingface/<besitzer>/<repo>/<dateiname>`.
/// Nur der Dateiname wird übernommen, ohne Verzeichnisse und Tricks wie `..`.
pub fn local_path(repo: &str, file_path: &str) -> std::result::Result<PathBuf, String> {
    validate_repo(repo).map_err(|e| e.to_string())?;
    let name = file_path.rsplit('/').next().unwrap_or(file_path);
    if name.is_empty() || name.starts_with('.') || name.contains('\\') || name.contains(':') {
        return Err(format!("unsicherer Dateiname im Repo: {file_path:?}"));
    }
    let Some((owner, repo_name)) = repo.split_once('/') else {
        return Err(format!("Repo ohne Besitzer: {repo:?}"));
    };
    Ok(llmc_core::paths::models_dir().join("huggingface").join(owner).join(repo_name).join(name))
}

/// Modell-ID einer geladenen Datei (ohne `.gguf` und ohne Teilnummer).
pub fn model_id(path: &Path) -> String {
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    match stem.rsplit_once("-00001-of-") {
        Some((base, _)) => base.to_string(),
        None => stem,
    }
}

pub fn resolve_url(repo: &str, path: &str) -> String {
    format!("{BASE}/{repo}/resolve/main/{path}")
}

pub fn part_path(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_owned();
    s.push(".part");
    PathBuf::from(s)
}

/// `owner/name`, nur sichere Zeichen.
pub fn validate_repo(repo: &str) -> Result<()> {
    let parts: Vec<&str> = repo.split('/').collect();
    let ok = parts.len() == 2
        && parts.iter().all(|p| {
            !p.is_empty()
                && !p.starts_with('.')
                && p.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
        });
    if ok {
        Ok(())
    } else {
        Err(HubError::Other(format!("ungültiger Repo-Name {repo:?} (erwartet: besitzer/name)")))
    }
}

async fn sha256_file(path: &Path) -> Result<String> {
    let mut f = tokio::fs::File::open(path).await?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Hilfsdateien, die kein eigenständiges Chat-Modell sind.
pub fn auxiliary_kind(file_name: &str) -> Option<&'static str> {
    let n = file_name.to_ascii_lowercase();
    if n.contains("mmproj") {
        Some("Bild-Projektor")
    } else if n.contains("imatrix") {
        Some("imatrix-Daten")
    } else if n.starts_with("mtp-") || n.contains("-mtp-") {
        Some("MTP-Kopf")
    } else {
        None
    }
}

/// Erkennt `name-00001-of-00003.gguf` und gibt (Stamm, Teil, Anzahl) zurück.
fn split_info(path: &str) -> Option<(String, u32, u32)> {
    let stem = path.strip_suffix(".gguf").or_else(|| path.strip_suffix(".GGUF"))?;
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (base, part) = rest.rsplit_once('-')?;
    Some((base.to_string(), part.parse().ok()?, total.parse().ok()?))
}

fn group_variants(repo: &str, files: Vec<RemoteFile>) -> Vec<Variant> {
    use std::collections::BTreeMap;
    let mut groups: BTreeMap<String, Vec<(u32, RemoteFile)>> = BTreeMap::new();
    for f in files {
        match split_info(&f.path) {
            Some((base, part, _)) => groups.entry(base).or_default().push((part, f)),
            None => groups.entry(f.path.clone()).or_default().push((1, f)),
        }
    }
    let mut out: Vec<Variant> = groups
        .into_iter()
        .map(|(_, mut parts)| {
            parts.sort_by_key(|(p, _)| *p);
            let files: Vec<RemoteFile> = parts.into_iter().map(|(_, f)| f).collect();
            let name = files[0].path.rsplit('/').next().unwrap_or(&files[0].path).to_ascii_lowercase();
            Variant {
                repo: repo.to_string(),
                quant: quant_from_filename(&files[0].path),
                auxiliary: auxiliary_kind(&name).map(str::to_owned),
                files,
            }
        })
        .collect();
    out.sort_by_key(|v| (v.auxiliary.is_some(), v.total_size()));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rf(path: &str, size: u64) -> RemoteFile {
        RemoteFile { path: path.into(), size, sha256: None }
    }

    fn variant(name: &str, quant: &str, size: u64) -> Variant {
        Variant { repo: "a/b".into(), quant: Some(quant.into()), files: vec![rf(name, size)], auxiliary: None }
    }

    #[test]
    fn picks_q4_k_m_by_default_and_falls_back_sensibly() {
        let all = vec![variant("a-Q8_0.gguf", "Q8_0", 100), variant("a-Q4_K_M.gguf", "Q4_K_M", 60), variant("a-Q2_K.gguf", "Q2_K", 30)];
        assert_eq!(pick_variant(&all, None, None).unwrap().quant.as_deref(), Some("Q4_K_M"));
        let no_q4 = vec![variant("a-Q8_0.gguf", "Q8_0", 100), variant("a-Q5_K_M.gguf", "Q5_K_M", 70), variant("a-Q4_K_S.gguf", "Q4_K_S", 57)];
        assert_eq!(pick_variant(&no_q4, None, None).unwrap().quant.as_deref(), Some("Q4_K_S"));
        assert!(pick_variant(&all, Some("Q6_K"), None).is_err());
        assert_eq!(pick_variant(&all, None, Some("a-Q2_K.gguf")).unwrap().quant.as_deref(), Some("Q2_K"));
    }

    #[test]
    fn groups_split_files_and_projectors() {
        let v = group_variants(
            "a/b",
            vec![
                rf("Q8_0/model-Q8_0-00002-of-00002.gguf", 5),
                rf("Q8_0/model-Q8_0-00001-of-00002.gguf", 10),
                rf("model-Q4_K_M.gguf", 8),
                rf("mmproj-F16.gguf", 1),
                rf("imatrix_unsloth.gguf", 1),
            ],
        );
        assert_eq!(v.len(), 4);
        assert_eq!(v[0].quant.as_deref(), Some("Q4_K_M"));
        assert_eq!(v[1].files.len(), 2);
        assert_eq!(v[1].total_size(), 15);
        assert!(v[1].files[0].path.contains("00001"));
        assert!(v[2].auxiliary.is_some() && v[3].auxiliary.is_some());
    }

    #[test]
    fn local_paths_are_sanitized() {
        assert!(local_path("a/b", "Q8_0/model-Q8_0.gguf").unwrap().ends_with("model-Q8_0.gguf"));
        assert!(local_path("a/b", "../..").is_err());
        assert!(local_path("a/b", "x/.hidden.gguf").is_err());
        assert!(local_path("a/b", "C:evil.gguf").is_err());
        assert!(local_path("../x", "m.gguf").is_err());
    }

    #[test]
    fn model_id_drops_part_numbers() {
        assert_eq!(model_id(Path::new("x/m-Q8_0-00001-of-00002.gguf")), "m-Q8_0");
        assert_eq!(model_id(Path::new("x/m-Q4_K_M.gguf")), "m-Q4_K_M");
    }

    #[test]
    fn validates_repo_names() {
        assert!(validate_repo("bartowski/Qwen2.5-7B-Instruct-GGUF").is_ok());
        assert!(validate_repo("../etc").is_err());
        assert!(validate_repo("a/b/c").is_err());
        assert!(validate_repo("a/..").is_err());
    }
}
