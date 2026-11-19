//! The `routes` file (deploy/manager/routes.toml, docs/MANAGER.md §3.2): the public IDs besides the
//! models. One table an ID:
//!
//! ```toml
//! [krea2-edit]
//! model = "krea2"                         # the worker it goes to (a [model:NAME] that is served)
//! name = "Krea 2 Identity Edit"           # /v1/models `name` and `description`; listed = false hides it
//! description = "..."
//! set = { mode = "identity_edit" }        # fields that replace what the client sent (objects whole)
//! defaults = { lora_profile = "skye" }    # fields set only when the request lacks them
//!
//! ["krea2-{profile}"]                     # one ID per LoRA profile of the model
//! model = "krea2"
//! for-each = "lora-profile"
//! skip = ["default", "base", "edit"]
//! defaults = { lora_profile = "{profile}" }
//! ```
//!
//! An ID with neither `set` nor `defaults` is an alias: the name only. `{profile}` is replaced in
//! the ID, `name`, `description` and every string in `set` and `defaults`. The profiles are the
//! ones the engine reads: the model's `image-aux-config` JSON names a `lora_profiles_file`
//! (core/gen/qwen_pipeline.cpp). A profile whose LoRA file is missing from the model's `lora-dir`
//! is left out with a warning (the engine could not serve it), not an error: a start still serves
//! everything else.

use crate::config::{resolve_path, Config, Route};
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct Spec {
    model: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default = "yes")]
    listed: bool,
    #[serde(default)]
    set: toml::Table,
    #[serde(default)]
    defaults: toml::Table,
    for_each: Option<String>,
    #[serde(default)]
    skip: Vec<String>,
}

fn yes() -> bool {
    true
}

/// The routes in `path`, in file order, each ID added to `ids` (an ID already there is an error),
/// and the warnings.
pub fn load(cfg: &Config, path: &Path, ids: &mut HashSet<String>) -> Result<(Vec<(String, Route)>, Vec<String>), String> {
    let ps = path.display().to_string();
    let text = std::fs::read_to_string(path).map_err(|e| format!("routes {ps}: {e}"))?;
    let table: toml::Table = toml::from_str(&text).map_err(|e| format!("routes {ps}: {e}"))?;
    let (mut out, mut warnings) = (Vec::new(), Vec::new());
    for (id, v) in table {
        let spec: Spec = v.try_into().map_err(|e: toml::de::Error| format!("routes {ps}: [{id}]: {}", e.message()))?;
        if cfg.model(&spec.model).is_none() {
            return Err(format!("routes {ps}: [{id}] names model '{}', which is not served", spec.model));
        }
        let mut params = Map::new();
        for (k, v) in &spec.set {
            params.insert(k.clone(), json(v));
        }
        for (k, v) in &spec.defaults {
            if spec.set.contains_key(k) {
                return Err(format!("routes {ps}: [{id}]: {k} is in both set and defaults"));
            }
            params.insert(format!("{k}?"), json(v));
        }
        let route = Route { model: spec.model.clone(), params, name: spec.name, description: spec.description, listed: spec.listed };
        let mut add = |id: String, route: Route, ids: &mut HashSet<String>| -> Result<(), String> {
            if !ids.insert(id.clone()) {
                return Err(format!("routes {ps}: {id} is already an ID"));
            }
            out.push((id, route));
            Ok(())
        };
        match spec.for_each.as_deref() {
            None => {
                if id.contains("{profile}") {
                    return Err(format!("routes {ps}: [{id}] has {{profile}} but no for-each = \"lora-profile\""));
                }
                add(id, route, ids)?;
            }
            Some("lora-profile") => {
                if !id.contains("{profile}") {
                    return Err(format!("routes {ps}: [{id}]: for-each needs {{profile}} in the ID"));
                }
                let (file, profiles) = lora_profiles(cfg, &spec.model).map_err(|e| format!("routes {ps}: [{id}]: {e}"))?;
                for s in &spec.skip {
                    if !profiles.iter().any(|(n, _)| n == s) {
                        return Err(format!("routes {ps}: [{id}]: skip names '{s}', which {} does not have", file.display()));
                    }
                }
                let dir = cfg.engine_opt(&spec.model, "lora-dir").map(|d| resolve_path(&cfg.path, &d));
                for (profile, files) in profiles {
                    if spec.skip.contains(&profile) {
                        continue;
                    }
                    let one = id.replace("{profile}", &profile);
                    if let Some(dir) = &dir {
                        if let Some(f) = files.iter().find(|f| !dir.join(f).is_file()) {
                            warnings.push(format!(
                                "routes {ps}: {one} left out: profile '{profile}' in {} names {f}, which is not in {}",
                                file.display(),
                                dir.display()
                            ));
                            continue;
                        }
                    }
                    add(one, substitute(&route, &profile), ids)?;
                }
            }
            Some(other) => return Err(format!("routes {ps}: [{id}]: for-each = \"{other}\": only \"lora-profile\"")),
        }
    }
    Ok((out, warnings))
}

fn json(v: &toml::Value) -> Value {
    serde_json::to_value(v).unwrap_or(Value::Null)
}

fn substitute(r: &Route, profile: &str) -> Route {
    fn walk(v: &Value, p: &str) -> Value {
        match v {
            Value::String(s) => Value::String(s.replace("{profile}", p)),
            Value::Array(a) => Value::Array(a.iter().map(|x| walk(x, p)).collect()),
            Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (k.clone(), walk(x, p))).collect()),
            x => x.clone(),
        }
    }
    Route {
        model: r.model.clone(),
        params: r.params.iter().map(|(k, v)| (k.clone(), walk(v, profile))).collect(),
        name: r.name.replace("{profile}", profile),
        description: r.description.replace("{profile}", profile),
        listed: r.listed,
    }
}

/// The model's LoRA profiles, as the engine finds them: `image-aux-config` (relative to the settings
/// file) names a JSON whose `lora_profiles_file` (relative to that JSON) maps each profile to its
/// adapters' `filename`s. In file order.
pub fn lora_profiles(cfg: &Config, model: &str) -> Result<(PathBuf, Vec<(String, Vec<String>)>), String> {
    let aux = cfg
        .engine_opt(model, "image-aux-config")
        .ok_or_else(|| format!("model {model} has no image-aux-config, so no LoRA profiles"))?;
    let aux = resolve_path(&cfg.path, &aux);
    let read = |p: &Path| -> Result<Value, String> {
        let t = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
        serde_json::from_str(&t).map_err(|e| format!("{}: {e}", p.display()))
    };
    let j = read(&aux)?;
    let rel = j
        .get("lora_profiles_file")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{} names no lora_profiles_file", aux.display()))?;
    let file = aux.parent().unwrap_or(Path::new(".")).join(rel);
    let Value::Object(obj) = read(&file)? else { return Err(format!("{}: not a JSON object", file.display())) };
    let mut out = Vec::new();
    for (name, stack) in obj {
        let Some(stack) = stack.as_array() else { return Err(format!("{}: profile '{name}' is not a list", file.display())) };
        let files = stack.iter().filter_map(|e| e.get("filename").and_then(Value::as_str).map(String::from)).collect();
        out.push((name, files));
    }
    Ok((file, out))
}
