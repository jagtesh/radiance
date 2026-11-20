//! Resolve the ordered LoRA selection for a new Lab recipe.
use crate::config::{resolve_path, Config};
use crate::manager::Manager;
use crate::routes_file::{lora_catalog, LoraCatalog};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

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

pub(crate) fn resolve(manager: &Manager, model: &str, stack: &Value) -> Result<Value, String> {
    let cfg = manager.cfg();
    if model != MODEL || cfg.model(model).is_none() {
        return Err(format!("unsupported experiment model {model}"));
    }
    let profile = if stack.as_str() == Some("default") {
        Some(aux_default(&cfg, model)?)
    } else {
        stack.as_str().map(str::to_owned)
    };
    let catalog = if profile.as_deref() == Some("base") {
        return Ok(json!({"adapters":[]}));
    } else {
        available(&cfg, model)?
    };
    let selected: Vec<Selection> = if let Some(profile) = profile {
        catalog.stacks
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
        if !catalog.files.contains_key(&s.name) {
            return Err(format!("unknown adapter {}", s.name));
        }
        adapters.push(json!({"name":s.name,"weight":s.weight}));
    }
    Ok(json!({"adapters":adapters}))
}
