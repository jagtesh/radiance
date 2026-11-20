//! Resolve editable names once. Continuations carry ordered weights and exact local file
//! identities. Editing a profile never reinterprets a published revision.
use crate::config::{resolve_path, Config};
use crate::manager::Manager;
use crate::routes_file::{lora_catalog, LoraCatalog};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

const MODEL: &str = "krea2";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Custom {
    adapters: Vec<Selection>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Selection {
    name: String,
    weight: f64,
}

fn setting_path(cfg: &Config, model: &str, key: &str) -> Result<PathBuf, String> {
    let path = cfg
        .engine_opt(model, key)
        .ok_or_else(|| format!("{model} has no {key} configured"))?;
    Ok(resolve_path(&cfg.path, &path))
}

fn aux_default(cfg: &Config, model: &str) -> Result<String, String> {
    let p = setting_path(cfg, model, "image-aux-config")?;
    let file = fs::File::open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    let aux: Value = serde_json::from_reader(file).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(aux["default_lora_profile"]
        .as_str()
        .unwrap_or("base")
        .to_owned())
}

fn valid_stem(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 200
        && !name.starts_with(['.', '/'])
        && !name.contains("..")
        && !name.contains("//")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-./ ()+,".contains(&b))
}

fn available(cfg: &Config, model: &str) -> Result<LoraCatalog, String> {
    let (_, mut catalog) = lora_catalog(cfg, model)?;
    // Same custom file selection as the generation route: named aliases and up to two
    // levels of .safetensors beneath lora-dir. Configured aliases take precedence.
    if let Some(dir) = cfg.engine_opt(model, "lora-dir") {
        let root = resolve_path(&cfg.path, &dir);
        let mut dirs = vec![root.clone()];
        while let Some(dir) = dirs.pop() {
            let entries = fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            for entry in entries {
                let path = entry.map_err(|e| e.to_string())?.path();
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                if name.starts_with('.') {
                    continue;
                }
                if dir == root && path.is_dir() {
                    dirs.push(path);
                    continue;
                }
                let rel = path.strip_prefix(&root).unwrap().to_string_lossy();
                if let Some(stem) = rel.strip_suffix(".safetensors").filter(|s| valid_stem(s)) {
                    if path.is_file() {
                        catalog.files.entry(stem.into()).or_insert(path);
                    }
                }
            }
        }
    }
    Ok(catalog)
}

fn configured_size(cfg: &Config, key: &str) -> Option<u32> {
    let name = format!("pipeline.default_{key}=");
    cfg.model(MODEL)?
        .engine
        .iter()
        .rev()
        .filter(|(k, _)| k == "model-meta")
        .find_map(|(_, v)| v.strip_prefix(&name).and_then(|n| n.parse().ok()))
}

pub(crate) fn catalog(manager: &Manager) -> Result<Value, String> {
    let cfg = manager.cfg();
    if cfg.model(MODEL).is_none() {
        return Ok(json!({"models":[]}));
    }
    let c = available(&cfg, MODEL)?;
    let default = aux_default(&cfg, MODEL)?;
    let profiles: Vec<_> = c.stacks.iter().map(|(name, stack)| json!({
        "name":name,"adapters":stack.iter().map(|(n,w)| json!({"name":n,"weight":w})).collect::<Vec<_>>()
    })).collect();
    Ok(
        json!({"models":[{"id":MODEL,"name":"Krea 2","default_profile":default,"profiles":profiles,
        "adapters":c.files.keys().map(|n| json!({"name":n})).collect::<Vec<_>>(),
        "samplers":["flow_euler"], "steps":configured_size(&cfg,"steps"),
        "width":configured_size(&cfg,"width"),"height":configured_size(&cfg,"height")}]}),
    )
}

// Linux file identity detects replacement, truncation and in-place edits without
// rereading multi-GiB model weights on every step. Keep nanoseconds exact on the wire.
fn file_id(path: &Path) -> Result<Value, String> {
    let path = std::path::absolute(path).map_err(|e| e.to_string())?;
    let m = fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !m.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    Ok(file_identity(&path, &m))
}

pub(crate) fn file_identity(path: &Path, m: &fs::Metadata) -> Value {
    json!({"path":path, "device":m.dev(), "inode":m.ino(), "size":m.len(),
        "ctime_s":m.ctime(), "ctime_ns":m.ctime_nsec()})
}

fn build_files(manager: &Manager, cfg: &Config, model: &str) -> Result<Vec<Value>, String> {
    let mut paths = vec![
        manager.binary.clone(),
        setting_path(cfg, model, "model")?,
        setting_path(cfg, model, "image-aux-config")?,
        manager.radiance_home.join("architectures/krea2.so"),
    ];
    for sub in ["kernels", "quantizers"] {
        let dir = manager.radiance_home.join(sub);
        for e in fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            let p = e.map_err(|e| e.to_string())?.path();
            if p.extension().is_some_and(|e| e == "so") {
                paths.push(p);
            }
        }
    }
    paths.sort();
    paths.iter().map(|p| file_id(p)).collect()
}

fn configuration(
    manager: &Manager,
    model: &str,
    startup_files: &[Value],
) -> Result<String, String> {
    let w = manager
        .worker(model)
        .ok_or_else(|| format!("model {model} is unavailable"))?;
    let inner = w.inner.lock().unwrap();
    let resolved = inner.resolved.as_ref().map_err(ToString::to_string)?;
    if let Some(pid) = inner.pid {
        if inner.running_fp.as_ref() != Some(&resolved.fingerprint) {
            return Err(format!(
                "the running {model} worker has different engine options"
            ));
        }
        // These files are opened or loaded into VRAM at startup. A new tree may
        // only claim the on-disk generation if this worker could have loaded it.
        if let Some(launched) = inner
            .launched_at
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        {
            for file in startup_files {
                let stamp = i128::from(file["ctime_s"].as_i64().ok_or("invalid file timestamp")?)
                    * 1_000_000_000
                    + i128::from(file["ctime_ns"].as_i64().ok_or("invalid file timestamp")?);
                if stamp > launched.as_nanos() as i128 {
                    return Err(format!(
                        "{} changed since the {model} worker started",
                        file["path"].as_str().unwrap_or("model asset")
                    ));
                }
            }
        }
        let exe = fs::metadata(format!("/proc/{pid}/exe"))
            .map_err(|e| format!("could not identify the running {model} worker: {e}"))?;
        let installed = fs::metadata(&manager.binary)
            .map_err(|e| format!("{}: {e}", manager.binary.display()))?;
        if (exe.dev(), exe.ino()) != (installed.dev(), installed.ino()) {
            return Err(format!(
                "the running {model} worker uses a previous engine build"
            ));
        }
    }
    Ok(resolved.fingerprint.clone())
}

pub(crate) fn resolve(manager: &Manager, model: &str, stack: &Value) -> Result<Value, String> {
    let cfg = manager.cfg();
    if model != MODEL || cfg.model(model).is_none() {
        return Err(format!("unsupported experiment model {model}"));
    }
    let c = available(&cfg, model)?;
    let selected: Vec<Selection> = if let Some(profile) = stack.as_str() {
        let profile = if profile == "default" {
            aux_default(&cfg, model)?
        } else {
            profile.into()
        };
        if profile == "base" {
            vec![]
        } else {
            c.stacks
                .iter()
                .find(|(n, _)| n == &profile)
                .ok_or_else(|| format!("unknown profile {profile}"))?
                .1
                .iter()
                .map(|(name, weight)| Selection {
                    name: name.clone(),
                    weight: *weight,
                })
                .collect()
        }
    } else {
        serde_json::from_value::<Custom>(stack.clone())
            .map_err(|e| format!("invalid custom stack: {e}"))?
            .adapters
    };
    if selected.len() > 16 {
        return Err("at most 16 adapters per stack".into());
    }
    let mut names = BTreeSet::new();
    let mut adapters = Vec::new();
    for s in selected {
        if !names.insert(s.name.clone())
            || !s.weight.is_finite()
            || s.weight == 0.
            || s.weight.abs() > 16.
        {
            return Err(format!(
                "{} requires one nonzero weight within [-16, 16]",
                s.name
            ));
        }
        let p = c
            .files
            .get(&s.name)
            .ok_or_else(|| format!("unknown adapter {}", s.name))?;
        adapters.push(json!({"name":s.name,"weight":s.weight,"file": file_id(p)?}));
    }
    let files = build_files(manager, &cfg, model)?;
    let configuration = configuration(manager, model, &files)?;
    Ok(json!({"model":model, "adapters":adapters, "files":files, "configuration":configuration}))
}

pub(crate) fn verify(manager: &Manager, pins: &Value) -> Result<(), String> {
    let model = pins["model"].as_str().ok_or("invalid pinned model")?;
    let cfg = manager.cfg();
    let files = pins["files"].as_array().ok_or("invalid pinned build")?;
    if pins["configuration"] != configuration(manager, model, files)? {
        return Err(format!(
            "the resolved engine configuration for {model} changed"
        ));
    }
    // Also catch a new plugin or a change in which file the model section names.
    let current = build_files(manager, &cfg, model)?;
    for f in files.iter().chain(
        pins["adapters"]
            .as_array()
            .ok_or("invalid pinned adapters")?
            .iter()
            .map(|a| &a["file"]),
    ) {
        let path = f["path"].as_str().ok_or("invalid pinned file path")?;
        if &file_id(Path::new(path))? != f {
            return Err(format!("pinned asset changed: {path}"));
        }
    }
    if &current != files {
        return Err(format!("the installed plugin set for {model} changed"));
    }
    Ok(())
}

pub(crate) fn resolve_compatible(
    manager: &Manager,
    model: &str,
    adapters: Value,
    previous: &Value,
) -> Result<Value, String> {
    let current = resolve(manager, model, &json!({"adapters": adapters}))?;
    verify_recipe_pins(manager, model, previous, &current)?;
    Ok(current)
}

// A checkpoint can span engine builds if its recipe pins still match.
pub(crate) fn verify_recipe_pins(
    manager: &Manager,
    model: &str,
    previous: &Value,
    current: &Value,
) -> Result<(), String> {
    if previous == current {
        return Ok(());
    }
    if previous["model"] != current["model"]
        || previous["configuration"] != current["configuration"]
        || previous["adapters"] != current["adapters"]
    {
        return Err("the pinned engine options or adapters changed".into());
    }
    let cfg = manager.cfg();
    for key in ["model", "image-aux-config"] {
        let path = setting_path(&cfg, model, key)?;
        let path = std::path::absolute(path).map_err(|e| e.to_string())?;
        let find = |pins: &Value| {
            pins["files"]
                .as_array()
                .and_then(|files| files.iter().find(|file| file["path"] == json!(path)))
                .cloned()
        };
        let identity = find(previous);
        if identity.is_none() || identity != find(current) {
            return Err(format!("pinned {key} changed: {}", path.display()));
        }
    }
    Ok(())
}


// Legacy revisions lack executable digests, so use their file identity for the
// engine too. The recipe pins have already been compared separately.
pub(crate) fn build_files_changed(
    manager: &Manager,
    previous: &Value,
    current: &Value,
    has_provenance: bool,
) -> bool {
    let Ok(engine) = std::path::absolute(&manager.binary) else {
        return previous["files"] != current["files"];
    };
    let files = |pins: &Value| {
        pins["files"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|file| !has_provenance || file["path"] != json!(engine))
            .cloned()
            .collect::<Vec<_>>()
    };
    files(previous) != files(current)
}
