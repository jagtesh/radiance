//! The `routes` file (routes.toml, docs/MANAGER.md §3.2): the public IDs besides the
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
//! ones the engine reads: the `[MODEL:PROFILE]` sections of the lora.conf the model's `lora-conf`
//! names (core/gen/lora_conf.h). A profile whose LoRA file is missing is left out with a warning
//! (the engine could not serve it), not an error: a start still serves everything else.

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
                for (profile, files) in profiles {
                    if spec.skip.contains(&profile) {
                        continue;
                    }
                    let one = id.replace("{profile}", &profile);
                    if let Some((lora, f)) = files.iter().find(|(_, f)| !f.is_file()) {
                        warnings.push(format!(
                            "routes {ps}: {one} left out: profile '{profile}' in {} uses {lora}, whose file {} is not there",
                            file.display(),
                            f.display()
                        ));
                        continue;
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

/// The model's LoRA profiles, as the engine reads them (core/gen/lora_conf.h): the lora.conf its
/// `lora-conf` names (relative to the settings file); `[MODEL]` maps each LoRA to its file (a bare
/// name in the model's `lora-dir`, a path with a '/' relative to lora.conf), each `[MODEL:PROFILE]`
/// is a stack; MODEL is the model's `lora-conf-model` when it has one. In file order, each profile
/// with its LoRAs and their files.
pub fn lora_profiles(cfg: &Config, model: &str) -> Result<(PathBuf, Vec<(String, Vec<(String, PathBuf)>)>), String> {
    let (file, catalog) = lora_catalog(cfg, model)?;
    let profiles = catalog.stacks.into_iter().map(|(name, stack)| {
        let files = stack.into_iter().map(|(n, _)| (n.clone(), catalog.files[&n].clone())).collect();
        (name, files)
    }).collect();
    Ok((file, profiles))
}

pub(crate) struct LoraCatalog {
    pub files: std::collections::BTreeMap<String, PathBuf>,
    pub stacks: Vec<(String, Vec<(String, f64)>)>,
}

pub(crate) fn lora_catalog(cfg: &Config, served: &str) -> Result<(PathBuf, LoraCatalog), String> {
    let conf = cfg
        .engine_opt(served, "lora-conf")
        .ok_or_else(|| format!("model {served} has no lora-conf, so no LoRA profiles"))?;
    // The sections are the model's own, or those its lora-conf-model names (a variant's).
    let model = cfg.lora_conf_model(served);
    let model = model.as_str();
    let file = resolve_path(&cfg.path, &conf);
    let fs = file.display().to_string();
    let text = std::fs::read_to_string(&file).map_err(|e| format!("{fs}: {e}"))?;
    let secs = crate::config::parse_ini(&text, &fs)?;
    let lora_dir = cfg.engine_opt(served, "lora-dir").map(|d| resolve_path(&cfg.path, &d));
    let base = file.parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut loras = std::collections::BTreeMap::new();
    for (name, lines) in &secs {
        if name != model {
            continue;
        }
        for l in lines {
            let v = &l.value;
            let p = if v.starts_with('/') {
                PathBuf::from(v)
            } else if v.contains('/') {
                base.join(v)
            } else {
                match &lora_dir {
                    Some(d) => d.join(v),
                    None => return Err(format!("{fs}: [{model}] {} = {v} is a bare file name, but {model} has no lora-dir", l.key)),
                }
            };
            loras.insert(l.key.clone(), p);
        }
    }
    let prefix = format!("{model}:");
    let mut out = Vec::new();
    for (name, lines) in &secs {
        let Some(profile) = name.strip_prefix(&prefix) else { continue };
        let mut stack = Vec::new();
        for l in lines {
            if !loras.contains_key(&l.key) {
                return Err(format!("{fs}: [{name}] names {}, which is not one of [{model}]'s LoRAs", l.key));
            }
            let w = l.value.parse::<f64>().map_err(|_| format!("{fs}: [{name}] {} needs a numeric strength", l.key))?;
            if !w.is_finite() || w == 0.0 || w.abs() > 16.0 {
                return Err(format!("{fs}: [{name}] {} strength must be nonzero and within [-16, 16]", l.key));
            }
            stack.push((l.key.clone(), w));
        }
        out.push((profile.to_string(), stack));
    }
    Ok((file, LoraCatalog { files: loras, stacks: out }))
}
