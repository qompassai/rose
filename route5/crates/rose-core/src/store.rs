//! The model store: rose's v2 on-disk layout, read-only.
//!
//! Layout (recon 2026-11-27): under the store root,
//! `manifests-v2/<registry>/<namespace>/<model>/<tag>` is a symlink
//! to the manifest blob in `blobs/`; the manifest names a config
//! blob and layer blobs (model GGUF, optional params, optional
//! template). A seat is a manifest tag with its baked parameters.

use crate::error::{CoreError, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct SeatInfo {
    /// Display name: the model layer's `from` when present (the
    /// canonical registry name), else the path-derived name.
    pub tag: String,
    /// Every name that resolves to this seat (path name, canonical
    /// name, bare `model:tag`).
    pub aliases: Vec<String>,
    pub blob_path: PathBuf,
    pub size_bytes: u64,
    pub digest: String,
    pub family: String,
    pub file_type: String,
    pub parameter_count: Option<u64>,
    /// The manifest params layer as JSON (empty object if none).
    pub params: Value,
    /// The manifest template layer text, when the seat carries one.
    /// (Corpus seats carry none — their GGUF template governs.)
    pub template_layer: Option<String>,
    /// Capabilities the manifest config blob declares, when it
    /// declares any (the incumbent's configCapabilities input).
    /// No seat in the current store declares any.
    pub capabilities: Vec<String>,
}

pub struct Store {
    root: PathBuf,
    seats: HashMap<String, SeatInfo>,
}

fn blob_file(root: &Path, digest: &str) -> PathBuf {
    root.join("blobs").join(digest.replacen(':', "-", 1))
}

impl Store {
    pub fn open(root: &Path) -> Result<Store> {
        let mut seats: HashMap<String, SeatInfo> = HashMap::new();
        let manifests = root.join("manifests-v2");
        for registry in subdirs(&manifests) {
            for namespace in subdirs(&registry) {
                for model in subdirs(&namespace) {
                    for tagfile in files(&model) {
                        let tag = tagfile
                            .file_name()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        let model_name = model
                            .file_name()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        if let Some(info) = read_seat(root, &tagfile, &model_name, &tag) {
                            for alias in &info.aliases {
                                seats.entry(alias.clone()).or_insert_with(|| info.clone());
                            }
                            seats.insert(info.tag.clone(), info);
                        }
                    }
                }
            }
        }
        Ok(Store {
            root: root.to_path_buf(),
            seats,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn lookup(&self, name: &str) -> Result<&SeatInfo> {
        if let Some(info) = self.seats.get(name) {
            return Ok(info);
        }
        // Bare names default to :latest, as in the incumbent.
        if !name.contains(':') {
            if let Some(info) = self.seats.get(&format!("{name}:latest")) {
                return Ok(info);
            }
        }
        Err(CoreError::not_found(format!("model '{name}' not found")))
    }

    pub fn list(&self) -> Vec<&SeatInfo> {
        let mut seen: Vec<&SeatInfo> = Vec::new();
        for info in self.seats.values() {
            if !seen
                .iter()
                .any(|s| s.digest == info.digest && s.tag == info.tag)
            {
                seen.push(info);
            }
        }
        seen.sort_by(|a, b| a.tag.cmp(&b.tag));
        seen
    }
}

fn subdirs(p: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(p) {
        for e in rd.flatten() {
            let path = e.path();
            if path.is_dir() {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

fn files(p: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(p) {
        for e in rd.flatten() {
            let path = e.path();
            if path.is_file() {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

fn read_seat(root: &Path, manifest_path: &Path, model_name: &str, tag: &str) -> Option<SeatInfo> {
    let manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(manifest_path).ok()?).ok()?;
    let layers = manifest.get("layers")?.as_array()?;
    let mut model_layer: Option<&Value> = None;
    let mut params = Value::Object(Default::default());
    let mut template_layer: Option<String> = None;
    let mut canonical: Option<String> = None;
    for layer in layers {
        let media = layer.get("mediaType")?.as_str()?;
        let digest = layer.get("digest")?.as_str()?;
        match media {
            "application/vnd.ollama.image.model" => {
                model_layer = Some(layer);
                canonical = layer
                    .get("from")
                    .and_then(|v| v.as_str())
                    .map(str::to_string);
            }
            "application/vnd.ollama.image.params" => {
                let text = std::fs::read_to_string(blob_file(root, digest)).ok()?;
                params = serde_json::from_str(&text).unwrap_or(Value::Object(Default::default()));
            }
            "application/vnd.ollama.image.template" => {
                template_layer = std::fs::read_to_string(blob_file(root, digest)).ok();
            }
            _ => {}
        }
    }
    let model_layer = model_layer?;
    let digest = model_layer.get("digest")?.as_str()?.to_string();
    let size = model_layer.get("size")?.as_u64()?;
    let blob_path = blob_file(root, &digest);
    if !blob_path.exists() {
        return None;
    }
    let config_digest = manifest.get("config")?.get("digest")?.as_str()?;
    let config: Value =
        serde_json::from_str(&std::fs::read_to_string(blob_file(root, config_digest)).ok()?)
            .ok()?;
    let family = config
        .get("model_family")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();
    let file_type = config
        .get("file_type")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string();
    let capabilities = config
        .get("capabilities")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    // rose's GGUF metadata cache (best-effort): parameter count.
    let hex = digest.trim_start_matches("sha256:");
    let parameter_count = std::fs::read_dir(root.join("metadata"))
        .ok()
        .and_then(|rd| {
            rd.flatten().find_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                if name.contains(hex) {
                    let text = std::fs::read_to_string(e.path()).ok()?;
                    let v: Value = serde_json::from_str(&text).ok()?;
                    v.get("kv")?
                        .get("general.parameter_count")?
                        .as_str()?
                        .parse::<u64>()
                        .ok()
                } else {
                    None
                }
            })
        });

    let path_name = format!("{model_name}:{tag}");
    let display = canonical.clone().unwrap_or_else(|| path_name.clone());
    let mut aliases = vec![path_name];
    if let Some(c) = &canonical {
        aliases.push(c.clone());
        // registry-less canonical suffix: namespace/model:tag
        let parts: Vec<&str> = c.split('/').collect();
        if parts.len() >= 3 {
            aliases.push(parts[1..].join("/"));
        }
    }
    Some(SeatInfo {
        tag: display,
        aliases,
        blob_path,
        size_bytes: size,
        digest,
        family,
        file_type,
        parameter_count,
        params,
        template_layer,
        capabilities,
    })
}

/// The incumbent's "insert" capability for a seat (server/images.go
/// Capabilities()): granted only by an explicitly declared
/// capability or by the seat's legacy Go template referencing the
/// suffix variable (goTemplateCapabilities: the template's Vars()
/// contains "suffix"). It is NOT derived from the GGUF vocab's FIM
/// tokens — the pilot's first implementation read it from the
/// vocab, which is why qwen2.5-coder (FIM tokens present, no
/// suffix-bearing template, nothing declared) was wrongly served a
/// suffix request the incumbent refuses (corpus v14).
pub fn supports_insert(info: &SeatInfo) -> bool {
    if info.capabilities.iter().any(|c| c == "insert") {
        return true;
    }
    match &info.template_layer {
        Some(t) => go_template_vars_include_suffix(t),
        None => false,
    }
}

/// Approximation of Go template Vars() for the one variable the
/// capability rule reads: quoted literals are blanked first (a
/// ".Suffix" inside a string is not a variable), then a `.Suffix`
/// field access counts — but not the tail of a longer identifier
/// such as `.SuffixExtra`.
fn go_template_vars_include_suffix(template: &str) -> bool {
    let mut cleaned = String::with_capacity(template.len());
    let mut chars = template.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' | '\'' | '`' => {
                while let Some(d) = chars.next() {
                    if d == '\\' && c != '`' {
                        let _ = chars.next();
                        continue;
                    }
                    if d == c {
                        break;
                    }
                }
                cleaned.push(' ');
            }
            _ => cleaned.push(c),
        }
    }
    cleaned.match_indices(".Suffix").any(|(idx, _)| {
        !matches!(cleaned[idx + 7..].chars().next(), Some(c) if c.is_alphanumeric() || c == '_')
    })
}

#[cfg(test)]
mod insert_capability_tests {
    use super::go_template_vars_include_suffix;

    #[test]
    fn suffix_var_counts() {
        assert!(go_template_vars_include_suffix(
            "{{ if .Suffix }}x{{ end }}"
        ));
        assert!(go_template_vars_include_suffix(
            "{{ .Prompt }}{{ .Suffix }}"
        ));
    }

    #[test]
    fn literals_and_longer_names_do_not_count() {
        assert!(!go_template_vars_include_suffix(
            "{{ \"see .Suffix here\" }}"
        ));
        assert!(!go_template_vars_include_suffix("{{ .SuffixExtra }}"));
        assert!(!go_template_vars_include_suffix("{{ .Prompt }}"));
        assert!(!go_template_vars_include_suffix(""));
    }
}
