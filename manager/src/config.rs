//! radiance.conf as the manager reads it (docs/MANAGER.md §3): `[manager]`, one `[manager:NAME]`
//! per model that needs routing keys, and the list of `[model:NAME]` sections, which is the
//! registry. The engine reads the rest itself; the manager resolves each worker's options by
//! running the engine (resolve.rs).
//!
//! The file rules are the engine's (core/config.cpp load_config_file): `[section]` headers,
//! `name = value` lines, a comment starts a line with `#` or `;` or follows whitespace.

use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy)]
pub enum Kind {
    Int(i64, i64),
    /// A decimal number in [lo, hi].
    Float(f64, f64),
    Switch,
    Text,
    Path,
    Addr,
    List,
}

pub struct Spec {
    pub name: &'static str,
    pub default: &'static str,
    pub kind: Kind,
    pub help: &'static str,
}

const fn spec(name: &'static str, default: &'static str, kind: Kind, help: &'static str) -> Spec {
    Spec { name, default, kind, help }
}

/// `[manager]`. Every option has a default and a comment; radiance.defaults.conf lists them
/// (scripts/gen-defaults-conf.py from `radiance-manager --print-defaults`).
pub static MANAGER_SPECS: &[Spec] = &[
    spec("listen", "0.0.0.0:8000", Kind::Addr, "address:port the manager serves (clients, keys, routing)"),
    spec("experiment-store", "runtime/manager/experiments", Kind::Path, "durable image experiment records and artifacts; relative to radiance.conf; empty: disabled"),
    spec("mcp", "on", Kind::Switch, "serve MCP in this manager at /mcp, with the same API keys"),
    spec("mcp-store", "runtime/manager/mcp", Kind::Path, "MCP images and durable job records; relative to radiance.conf"),
    spec("mcp-public-url", "", Kind::Text, "public manager origin for MCP upload/image links and accepted browser Origin; empty: relative links and no browser origins"),
    spec("mcp-default-image", "", Kind::Text, "default served ID for generate_image; empty: clients must choose a model"),
    spec("mcp-default-edit", "", Kind::Text, "default served ID for edit_image; empty: clients must choose a model"),
    spec("mcp-max-jobs", "16", Kind::Int(1, 1024), "maximum active MCP jobs (set at manager startup)"),
    spec("mcp-wait-seconds", "180", Kind::Int(0, 3600), "wait this long for a media job before returning its pending generation_id"),
    spec("api-keys-file", "", Kind::Path, "one API key per line (mode 0600, outside version control); empty: no key needed. Sent as Authorization: Bearer, x-api-key or a Basic password"),
    spec("routes", "", Kind::Path, "TOML file of the public IDs besides the models (deploy/manager/routes.toml): each [ID] names its model, the request fields it sets, and its /v1/models name, description and listing; an ID with {profile} and for-each = \"lora-profile\" is one per LoRA profile of its model"),
    spec("worker-binary", "", Kind::Path, "the engine the workers run; empty: the radiance beside this executable (build/bin/radiance)"),
    spec("radiance-home", "", Kind::Path, "RADIANCE_HOME of the workers; empty: radiance_home beside bin/ (build/radiance_home)"),
    spec("worker-port-base", "18600", Kind::Int(1024, 65000), "first loopback port for workers; each model has a slot from here, the next free port if it is taken"),
    spec("worker-start-timeout-s", "600", Kind::Int(1, 86400), "a start that has not answered /health 200 by then is killed and counted failed"),
    spec("worker-stop-timeout-s", "45", Kind::Int(1, 3600), "SIGTERM, then SIGKILL after this long (the KV save is bounded by mem-kv-save-budget-ms)"),
    spec("worker-health-poll-ms", "250", Kind::Int(10, 10000), "readiness poll of a starting worker's /health"),
    spec("hold-timeout-s", "300", Kind::Int(1, 86400), "how long a request waits for its worker to become ready before 503 with Retry-After"),
    spec("retry-after-s", "5", Kind::Int(1, 3600), "Retry-After of a 503 from the manager (a worker starting, failed or unavailable)"),
    spec("retry-after-429-s", "1", Kind::Int(1, 3600), "Retry-After of the manager's own 429 (a worker's limit reached)"),
    spec("start-failure-backoff-s", "10", Kind::Int(0, 3600), "after a failed start, requests for that worker get 503 at once for this long"),
    spec("max-body-mib", "64", Kind::Int(1, 4096), "the largest request body, multipart image edits included (413 past it)"),
    spec("max-connections", "1024", Kind::Int(1, 1000000), "client connections served at once; more wait in the listen backlog"),
    spec("client-header-timeout-s", "60", Kind::Int(1, 3600), "silence allowed while a request's head is read, and a keep-alive connection's idle time"),
    spec("hot-cache", "on", Kind::Switch, "a manager-held memory file per model carries the KV a worker saves at exit to its next start (docs/MANAGER.md §7); off: the directories"),
    spec("hot-cache-cap-mib", "16384", Kind::Int(0, 1 << 30), "all models' hot caches together; a worker's save is capped at what the others leave"),
    spec("mem-layer-reclaim-timeout-ms", "30000", Kind::Int(1, 600000), "RAM layer reclaim deadline, including last-resort disk writes; no positive acknowledgement keeps the chunks"),
    spec("hot-cache-pool-chunk-mib", "256", Kind::Int(1, 65536), "the host-RAM pool's chunk: one pre-faulted memory file; a save gets as many as it needs (at most 250)"),
    spec("hot-cache-pool-initial-mib", "20480", Kind::Int(0, 1 << 30), "pool size filled and pre-faulted in the background at manager start, and kept under host pressure"),
    spec("hot-cache-pool-grow-watermark-mib", "2048", Kind::Int(0, 1 << 30), "the pool grows when its free pre-faulted space falls below this"),
    spec("hot-cache-pool-grow-step-mib", "2048", Kind::Int(1, 1 << 30), "how much the pool grows at a time, pre-faulted in the background"),
    spec("hot-cache-pool-max-mib", "49152", Kind::Int(0, 1 << 30), "the pool never grows past this (room for saved KV and every model's parked layers, as host RAM allows)"),
    spec("hot-cache-pool-shrink-below-mib", "8192", Kind::Int(0, 1 << 30), "MemAvailable less mem-host-reserve-mib under this: free chunks are released, then the layer copies still needed; growth leaves this much"),
    spec("hot-cache-pool-check-ms", "250", Kind::Int(10, 600000), "how often the pool re-faults returned chunks, grows and shrinks (an engine can take gigabytes of host RAM within a second)"),
    spec("hot-cache-pool-grow-room-mib", "4096", Kind::Int(0, 1 << 30), "the pool grows only while this much room would be left beyond hot-cache-pool-shrink-below-mib, so an engine's host claim does not at once take back what the pool just took"),
    spec("hot-cache-pool-regrow-hold-s", "60", Kind::Int(0, 86400), "after host pressure took anything back from the pool, it does not grow for this long"),
    spec("vram-blocks", "off", Kind::Switch, "phase 3e: workers started with --mem-vram-blocks back their weights pool with VRAM blocks the manager owns (HSA, loaded only when on), so a restart finds its weights on the card; idle blocks are released first when a claim needs memory"),
    // The arbitration's thresholds (docs/MANAGER.md §14: the manager decides, so every one of them
    // is the manager's; an engine refuses them by name). The names are the engine options they were.
    spec("mem-vram-reserve-mib", "256", Kind::Int(0, 1 << 30), "VRAM the arbiter never grants: the only VRAM floor. Written on every worker's command line as --vram-reserve-mib, so an engine sizes itself to leave it"),
    spec("mem-watermark-fraction", "0.03", Kind::Float(0.0, 1.0), "the VRAM high watermark as a fraction of the card, above mem-vram-watermark-floor-mib: headroom under it is LOW pressure"),
    spec("mem-vram-watermark-floor-mib", "512", Kind::Int(0, 1 << 30), "the smallest VRAM high watermark"),
    spec("mem-slack-fraction", "0.5", Kind::Float(0.0, 16.0), "a claim's plan asks for its need plus this fraction of the watermark (hysteresis, never a reason to stop an engine)"),
    spec("mem-slack-cap-mib", "256", Kind::Int(0, 1 << 30), "the most slack a claim's plan adds"),
    spec("mem-hold-min-ms", "2000", Kind::Int(0, 86400000), "anti-thrash: an extent restored less than this long ago is taken last"),
    spec("mem-hold-restore-multiple", "4", Kind::Float(0.0, 1000.0), "anti-thrash: or this many times its restore time, whichever is longer"),
    spec("mem-score-epsilon-ms", "50", Kind::Int(0, 86400000), "added to restore + park time in the victim score, so a free park does not divide by zero"),
    spec("mem-arbitration-rounds", "5", Kind::Int(1, 1000), "rounds a claim plans again at once after a shortfall; past them it retries every mem-arbiter-poll-ms until its timeout"),
    spec("mem-park-deadline-ms", "4000", Kind::Int(1, 86400000), "how long a park order may take: sent in the order, where the engine stops and answers with what it did"),
    spec("mem-credit-wait-multiple", "4", Kind::Float(0.0, 1000.0), "after the orders, wait for the card to show the memory free: this many times the calibrated credit time"),
    spec("mem-credit-wait-extra-ms", "2000", Kind::Int(0, 86400000), "plus this much"),
    spec("mem-exit-wait-ms", "30000", Kind::Int(0, 86400000), "how long the arbiter waits for an engine it stopped (rung 4) to be gone"),
    spec("mem-yield-after-ms", "0", Kind::Int(0, 86400000), "how long a claim waits on an active engine before that engine yields (new requests held, running ones finish)"),
    spec("mem-arbiter-poll-ms", "250", Kind::Int(1, 86400000), "the arbiter's wait before it plans again once a claim is past its rounds"),
    spec("mem-report-wait-ms", "750", Kind::Int(1, 86400000), "how long the arbiter waits for a worker's report (GET /admin/mem); no answer is planned as active"),
    spec("mem-grant-settle-ms", "20", Kind::Int(0, 10000), "a grant after parks waits this long: the driver wipes released VRAM shortly after its release"),
    spec("mem-free-poll-ms", "50", Kind::Int(1, 60000), "how often the arbiter reads the card's free memory while it waits for it"),
    spec("mem-pressure-poll-ms", "250", Kind::Int(10, 600000), "how often the manager measures each card's VRAM pressure; a change of level is told to every worker on it (PRESSURE)"),
    spec("persist-on-shutdown", "on", Kind::Switch, "at the manager's own stop, each hot cache is written to mem-kv-save-dir as a save file the next workers adopt"),
    spec("model-meta-file", "", Kind::Path, "JSON file of what each engine reported of itself when ready (context_length for /v1/models), kept across manager restarts; empty: memory only"),
    spec("log-ring-lines", "4000", Kind::Int(0, 10000000), "worker log lines kept in memory for /logs and /logs/stream"),
    spec("admin-loopback-only", "on", Kind::Switch, "/manager/* changes (reload, restart, start, stop) only from a loopback peer"),
];

/// `[manager:NAME]`.
pub static MODEL_SPECS: &[Spec] = &[
    spec("enabled", "on", Kind::Switch, "off: not served (the [model:NAME] section stays for a hand start)"),
    spec("listed", "on", Kind::Switch, "in /v1/models"),
    spec("capabilities-in", "", Kind::List, "what /v1/models reports the model takes (text, image)"),
    spec("capabilities-out", "", Kind::List, "what /v1/models reports the model gives (text, image)"),
    spec("supports-function-calling", "off", Kind::Switch, "advertise function calling in /model/info"),
    spec("image-reference-layout", "off", Kind::Switch, "image tools: aligned edit references and beside generation references (Krea Identity Edit V2)"),
    spec("display-name", "", Kind::Text, "/v1/models name"),
    spec("description", "", Kind::Text, "/v1/models description"),
    spec("max-in-flight", "0", Kind::Int(0, 1000000), "requests passed through at once; 0: the worker's max-queued-requests + max-waiting-requests"),
    spec("preload", "off", Kind::Switch, "start at manager start instead of on the first request"),
    spec("start-requests", "on", Kind::Switch, "off: a request never starts this worker (only POST /manager/start)"),
];

#[derive(Debug, Clone)]
pub struct Line {
    pub key: String,
    pub value: String,
    pub line: usize,
}

/// Sections in file order, each with its lines.
pub fn parse_ini(text: &str, path: &str) -> Result<Vec<(String, Vec<Line>)>, String> {
    let mut out: Vec<(String, Vec<Line>)> = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let n = i + 1;
        let mut s = raw.to_string();
        let b = s.as_bytes();
        let mut cut = None;
        for k in 0..b.len() {
            if (b[k] == b'#' || b[k] == b';') && (k == 0 || b[k - 1] == b' ' || b[k - 1] == b'\t') {
                cut = Some(k);
                break;
            }
        }
        if let Some(k) = cut {
            s.truncate(k);
        }
        let s = s.trim();
        if s.is_empty() {
            continue;
        }
        if s.starts_with('[') {
            if !s.ends_with(']') {
                return Err(format!("{path}:{n}: a section header ends with ']'"));
            }
            let name = s[1..s.len() - 1].trim().to_string();
            if !out.iter().any(|(x, _)| *x == name) {
                out.push((name, Vec::new()));
            }
            continue;
        }
        let Some(eq) = s.find('=') else {
            return Err(format!("{path}:{n}: expected 'name = value' inside a [section]"));
        };
        let Some(last) = out.last_mut() else {
            return Err(format!("{path}:{n}: expected 'name = value' inside a [section]"));
        };
        // A repeated section header appends to the first one, as the engine's map does.
        let sec = last.0.clone();
        let entry = out.iter_mut().find(|(x, _)| *x == sec).unwrap();
        entry.1.push(Line { key: s[..eq].trim().to_string(), value: s[eq + 1..].trim().to_string(), line: n });
    }
    Ok(out)
}

/// Option values with where each came from.
#[derive(Debug, Clone, Default)]
pub struct Values {
    pub v: BTreeMap<&'static str, (String, String)>,
}

impl Values {
    fn new(specs: &'static [Spec]) -> Values {
        let mut v = BTreeMap::new();
        for s in specs {
            v.insert(s.name, (s.default.to_string(), "default".to_string()));
        }
        Values { v }
    }
    pub fn get(&self, k: &str) -> &str {
        &self.v.get(k).unwrap_or_else(|| panic!("no option {k}")).0
    }
    pub fn int(&self, k: &str) -> i64 {
        self.get(k).parse().unwrap()
    }
    pub fn float(&self, k: &str) -> f64 {
        self.get(k).parse().unwrap()
    }
    pub fn on(&self, k: &str) -> bool {
        self.get(k) == "on"
    }
    pub fn list(&self, k: &str) -> Vec<String> {
        self.get(k).split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect()
    }
}

fn switch_value(v: &str) -> Option<&'static str> {
    match v {
        "on" | "true" | "yes" | "1" => Some("on"),
        "off" | "false" | "no" | "0" => Some("off"),
        _ => None,
    }
}

fn apply(specs: &'static [Spec], vals: &mut Values, lines: &[Line], src: &str, path: &str) -> Result<(), String> {
    for l in lines {
        let Some(s) = specs.iter().find(|s| s.name == l.key) else {
            return Err(format!("{path}:{}: unknown option '{}' in [{src}]", l.line, l.key));
        };
        let v = match s.kind {
            Kind::Switch => switch_value(&l.value)
                .ok_or_else(|| format!("{path}:{}: {} is a switch: on or off", l.line, l.key))?
                .to_string(),
            Kind::Int(lo, hi) => {
                let n: i64 = l
                    .value
                    .parse()
                    .map_err(|_| format!("{path}:{}: {} takes a whole number, not '{}'", l.line, l.key, l.value))?;
                if n < lo || n > hi {
                    return Err(format!("{path}:{}: {} must be in [{lo}, {hi}]", l.line, l.key));
                }
                n.to_string()
            }
            Kind::Float(lo, hi) => {
                let n: f64 = l
                    .value
                    .parse()
                    .map_err(|_| format!("{path}:{}: {} takes a number, not '{}'", l.line, l.key, l.value))?;
                if !n.is_finite() || n < lo || n > hi {
                    return Err(format!("{path}:{}: {} must be in [{lo}, {hi}]", l.line, l.key));
                }
                l.value.clone()
            }
            Kind::Addr => {
                l.value
                    .parse::<SocketAddr>()
                    .map_err(|_| format!("{path}:{}: {} takes address:port, not '{}'", l.line, l.key, l.value))?;
                l.value.clone()
            }
            _ => l.value.clone(),
        };
        vals.v.insert(s.name, (v, format!("{} [{src}]", Path::new(path).file_name().unwrap().to_string_lossy())));
    }
    Ok(())
}

/// A public ID besides the models (`routes` file): where it goes, what it does to a request, how
/// /v1/models lists it.
#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    pub model: String,
    /// Applied to a request body (routing::apply_params): `key` replaces, `key?` is set when absent.
    pub params: Map<String, Value>,
    pub name: String,
    pub description: String,
    pub listed: bool,
}

#[derive(Debug, Clone)]
pub struct ModelEntry {
    pub name: String,
    /// `use =` of its [model:NAME] section (text, image), for the report.
    pub use_: String,
    pub opts: Values,
    /// The engine's options in its [model:NAME] section, as written (the manager reads a few: where
    /// a generator's LoRA profiles are).
    pub engine: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub path: PathBuf,
    pub manager: Values,
    pub models: Vec<ModelEntry>,
    /// The `routes` file's IDs, in its order (generated ones in their profiles' order).
    pub routes: Vec<(String, Route)>,
    pub api_keys: Vec<String>,
    /// What loaded but deserves a look (a route whose LoRA file is missing, which is left out);
    /// `--check` prints them, a start or reload logs them.
    pub warnings: Vec<String>,
    /// [global], [text] and [image], as written: the fallbacks of an engine option.
    pub engine_sections: BTreeMap<String, Vec<(String, String)>>,
}

impl Config {
    pub fn model(&self, name: &str) -> Option<&ModelEntry> {
        self.models.iter().find(|m| m.name == name)
    }
    /// An engine option of a model as the engine resolves it from the file: its [model:NAME]
    /// section, then its `use` section ([text] or [image]), then [global]; the last line wins.
    pub fn engine_opt(&self, model: &str, key: &str) -> Option<String> {
        let m = self.model(model)?;
        let last = |lines: &[(String, String)]| lines.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.clone());
        last(&m.engine)
            .or_else(|| self.engine_sections.get(&m.use_).and_then(|l| last(l)))
            .or_else(|| self.engine_sections.get("global").and_then(|l| last(l)))
    }
    /// A path option: relative ones from the settings file's directory; None when empty.
    pub fn path_opt(&self, k: &str) -> Option<PathBuf> {
        let v = self.manager.get(k);
        if v.is_empty() {
            return None;
        }
        Some(resolve_path(&self.path, v))
    }
    pub fn listen(&self) -> SocketAddr {
        self.manager.get("listen").parse().unwrap()
    }
}

pub fn resolve_path(conf: &Path, v: &str) -> PathBuf {
    let p = Path::new(v);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        conf.parent().unwrap_or(Path::new(".")).join(p)
    }
}

/// Reads and checks everything the manager owns in `path`, plus the presets and key files it
/// names. Any error refuses the whole configuration.
pub fn load(path: &Path) -> Result<Config, String> {
    let ps = path.to_string_lossy().to_string();
    let text = std::fs::read_to_string(path).map_err(|e| format!("{ps}: cannot read: {e}"))?;
    load_text(path, &text)
}

pub fn load_text(path: &Path, text: &str) -> Result<Config, String> {
    let ps = path.to_string_lossy().to_string();
    let secs = parse_ini(text, &ps)?;
    let mut manager = Values::new(MANAGER_SPECS);
    let mut models: Vec<ModelEntry> = Vec::new();
    let mut engine_sections: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for (name, lines) in &secs {
        if name == "manager" {
            apply(MANAGER_SPECS, &mut manager, lines, name, &ps)?;
        } else if let Some(m) = name.strip_prefix("model:") {
            let use_ = lines.iter().rev().find(|l| l.key == "use").map(|l| l.value.clone()).unwrap_or_default();
            let engine = lines.iter().map(|l| (l.key.clone(), l.value.clone())).collect();
            models.push(ModelEntry { name: m.to_string(), use_, opts: Values::new(MODEL_SPECS), engine });
        } else if matches!(name.as_str(), "global" | "text" | "image") {
            engine_sections
                .entry(name.clone())
                .or_insert_with(Vec::new)
                .extend(lines.iter().map(|l| (l.key.clone(), l.value.clone())));
        }
    }
    for (name, lines) in &secs {
        if let Some(m) = name.strip_prefix("manager:") {
            let Some(e) = models.iter_mut().find(|e| e.name == m) else {
                return Err(format!("{ps}: [{name}] names no [model:{m}]"));
            };
            apply(MODEL_SPECS, &mut e.opts, lines, name, &ps)?;
        }
    }
    models.retain(|m| m.opts.on("enabled"));
    let mut cfg = Config {
        path: path.to_path_buf(),
        manager,
        models,
        routes: Vec::new(),
        api_keys: Vec::new(),
        warnings: Vec::new(),
        engine_sections,
    };

    // Every public ID names one worker.
    let mut ids: HashSet<String> = HashSet::new();
    for m in &cfg.models {
        if !ids.insert(m.name.clone()) {
            return Err(format!("{ps}: model {} twice", m.name));
        }
    }
    if let Some(p) = cfg.path_opt("routes") {
        let (routes, warnings) = crate::routes_file::load(&cfg, &p, &mut ids)?;
        cfg.routes = routes;
        cfg.warnings.extend(warnings);
    }
    if let Some(p) = cfg.path_opt("api-keys-file") {
        let t = std::fs::read_to_string(&p).map_err(|e| format!("api-keys-file {}: {e}", p.display()))?;
        cfg.api_keys = t
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(String::from)
            .collect();
        if cfg.api_keys.is_empty() {
            return Err(format!("api-keys-file {}: no key in it (leave the option empty for no keys)", p.display()));
        }
    }
    if cfg.manager.on("mcp") && cfg.path_opt("mcp-store").is_none() {
        return Err("mcp-store must not be empty when MCP is enabled".into());
    }
    let origin = cfg.manager.get("mcp-public-url").trim_end_matches('/');
    if !origin.is_empty() {
        let uri: hyper::Uri = origin.parse().map_err(|_| "mcp-public-url must be an http(s) origin")?;
        if !matches!(uri.scheme_str(), Some("http" | "https")) || uri.authority().is_none() || uri.authority().is_some_and(|a|a.as_str().contains('@')) || uri.path_and_query().is_some_and(|pq|pq.as_str()!="/") {
            return Err("mcp-public-url must be an http(s) origin without credentials, path or query".into());
        }
    }
    Ok(cfg)
}

/// `--print-config`: every [manager] option, then each model's, with value and source.
pub fn print_config(cfg: &Config) -> String {
    let mut s = String::new();
    for spec in MANAGER_SPECS {
        let (v, src) = &cfg.manager.v[spec.name];
        let shown = if spec.name == "api-keys-file" && !v.is_empty() {
            format!("{v} ({} keys)", cfg.api_keys.len())
        } else {
            v.clone()
        };
        s += &format!("{:<34} {:<48} [{}]\n", spec.name, shown, src);
    }
    for m in &cfg.models {
        for spec in MODEL_SPECS {
            let (v, src) = &m.opts.v[spec.name];
            s += &format!("{:<34} {:<48} [{}]\n", format!("{}.{}", m.name, spec.name), v, src);
        }
    }
    for (id, r) in &cfg.routes {
        let what = if r.params.is_empty() { "(alias)".to_string() } else { Value::Object(r.params.clone()).to_string() };
        s += &format!("{:<34} {:<48} [routes] {what}\n", format!("route {id}"), r.model);
    }
    s
}

/// `--print-defaults`: the [manager] part of radiance.defaults.conf.
pub fn print_defaults() -> String {
    fn line(k: &str, v: &str, help: &str) -> String {
        format!("{:<43} # {}\n", format!("{k} = {v}").trim_end(), help)
    }
    let mut s = String::from(
        "# ---- radiance manager (manager/, docs/MANAGER.md): read only by build/bin/radiance-manager;\n\
         # engines ignore these sections. Written by scripts/gen-defaults-conf.py from\n\
         # `radiance-manager --print-defaults`; the manager's tests fail when it drifts.\n\n[manager]\n",
    );
    for sp in MANAGER_SPECS {
        s += &line(sp.name, sp.default, sp.help);
    }
    s += "\n# One [manager:NAME] per model that needs routing keys; NAME is a [model:NAME] section.\n[manager:NAME]\n";
    for sp in MODEL_SPECS {
        s += &line(sp.name, sp.default, sp.help);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conf(text: &str) -> Result<Config, String> {
        load_text(Path::new("/tmp/radiance.conf"), text)
    }

    #[test]
    fn config_reads_the_registry_from_model_sections_and_routing_from_manager_sections() {
        let c = conf(
            "[global]\nhost = 127.0.0.1   # engine\n[model:radiance-swift]\nuse = text\nmodel = x.rad\n\
             [model:qwen-image]\nuse = image\nlora-dir = here\n[manager:qwen-image]\n\
             capabilities-in = text,image\n[manager]\nlisten = 127.0.0.1:9000\nmax-body-mib = 8\n",
        )
        .unwrap();
        assert_eq!(c.models.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), ["radiance-swift", "qwen-image"]);
        assert_eq!(c.models[1].use_, "image");
        assert_eq!(c.engine_opt("qwen-image", "lora-dir").as_deref(), Some("here"));
        assert_eq!(c.engine_opt("radiance-swift", "host").as_deref(), Some("127.0.0.1"));
        assert_eq!(c.engine_opt("radiance-swift", "lora-dir"), None);
        assert_eq!(c.models[1].opts.list("capabilities-in"), ["text", "image"]);
        assert_eq!(c.listen().port(), 9000);
        assert_eq!(c.manager.int("max-body-mib"), 8);
        assert_eq!(c.manager.int("hold-timeout-s"), 300);
        assert!(print_config(&c).contains("radiance.conf [manager]"));
    }

    #[test]
    fn config_refuses_unknown_options_bad_values_and_orphan_sections() {
        assert!(conf("[manager]\nlisten = nowhere\n").unwrap_err().contains("address:port"));
        assert!(conf("[manager]\nlisen = 1\n").unwrap_err().contains("unknown option 'lisen'"));
        assert!(conf("[manager]\nhot-cache = maybe\n").unwrap_err().contains("switch"));
        assert!(conf("[manager]\nmax-body-mib = 0\n").unwrap_err().contains("[1, 4096]"));
        assert!(conf("[manager:ghost]\nlisted = off\n").unwrap_err().contains("names no [model:ghost]"));
        assert!(conf("[model:a]\n[manager:a]\naliases = b\n").unwrap_err().contains("unknown option 'aliases'"));
        assert!(conf("key = 1\n").unwrap_err().contains("inside a [section]"));
        assert!(conf("[manager\n").unwrap_err().contains("ends with ']'"));
    }

    /// docs/MANAGER.md §14, step 4: the arbitration's thresholds are [manager] keys, each with the
    /// default the engine option had.
    #[test]
    fn config_the_arbiters_thresholds_are_manager_keys_with_the_engines_old_defaults() {
        let d = conf("[model:a]\n").unwrap();
        for (k, v) in [
            ("mem-vram-reserve-mib", "256"), ("mem-watermark-fraction", "0.03"), ("mem-vram-watermark-floor-mib", "512"),
            ("mem-slack-fraction", "0.5"), ("mem-slack-cap-mib", "256"), ("mem-hold-min-ms", "2000"),
            ("mem-hold-restore-multiple", "4"), ("mem-score-epsilon-ms", "50"), ("mem-arbitration-rounds", "5"),
            ("mem-park-deadline-ms", "4000"), ("mem-credit-wait-multiple", "4"), ("mem-credit-wait-extra-ms", "2000"),
            ("mem-exit-wait-ms", "30000"), ("mem-yield-after-ms", "0"), ("mem-arbiter-poll-ms", "250"),
            ("mem-report-wait-ms", "750"), ("mem-grant-settle-ms", "20"), ("mem-free-poll-ms", "50"),
            ("mem-pressure-poll-ms", "250"),
        ] {
            assert_eq!(d.manager.get(k), v, "{k}");
        }
        let c = conf("[manager]\nmem-vram-reserve-mib = 512\nmem-watermark-fraction = 0.015\nmem-credit-wait-multiple = 2.5\n").unwrap();
        assert_eq!(c.manager.int("mem-vram-reserve-mib"), 512);
        assert_eq!(c.manager.float("mem-watermark-fraction"), 0.015);
        assert_eq!(c.manager.float("mem-credit-wait-multiple"), 2.5);
        assert!(conf("[manager]\nmem-watermark-fraction = lots\n").unwrap_err().contains("takes a number"));
        assert!(conf("[manager]\nmem-watermark-fraction = 1.5\n").unwrap_err().contains("[0, 1]"));
        assert!(conf("[manager]\nmem-arbitration-rounds = 0\n").unwrap_err().contains("[1, 1000]"));
    }

    #[test]
    fn config_disabled_models_are_not_served() {
        let c = conf("[model:a]\n[model:b]\n[manager:b]\nenabled = off\n").unwrap();
        assert_eq!(c.models.len(), 1);
    }

    #[test]
    fn config_routes_and_keys_files() {
        let d = std::env::temp_dir().join(format!("rm-conf-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(
            d.join("routes.toml"),
            "# comment\n[krea2-skye]\nmodel = \"krea2\"\ndefaults = { lora_profile = \"skye\" }\n\
             [krea2-edit]\nmodel = \"krea2\"\nname = \"Edit\"\nset = { mode = \"identity_edit\" }\n[k2]\nmodel = \"krea2\"\n",
        )
        .unwrap();
        std::fs::write(d.join("keys"), "# keys\nk1\n\n k2 \n").unwrap();
        let text = "[model:krea2]\n[manager]\nroutes = routes.toml\napi-keys-file = keys\n";
        let c = load_text(&d.join("radiance.conf"), text).unwrap();
        let ids: Vec<&str> = c.routes.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, ["krea2-skye", "krea2-edit", "k2"]);   // file order
        assert_eq!(c.routes[0].1.params, serde_json::json!({"lora_profile?": "skye"}).as_object().unwrap().clone());
        assert_eq!((c.routes[1].1.name.as_str(), c.routes[1].1.params["mode"].as_str()), ("Edit", Some("identity_edit")));
        assert!(c.routes[2].1.params.is_empty());
        assert_eq!(c.api_keys, ["k1", "k2"]);
        assert!(print_config(&c).contains("(2 keys)"));
        assert!(!print_config(&c).contains("k1"));
        let bad = |routes: &str| {
            std::fs::write(d.join("routes.toml"), routes).unwrap();
            load_text(&d.join("radiance.conf"), text).unwrap_err()
        };
        assert!(bad("[x]\nmodel = \"nope\"\n").contains("not served"));
        assert!(bad("[krea2]\nmodel = \"krea2\"\n").contains("already an ID"));
        assert!(bad("[x]\nmodel = \"krea2\"\nparams = {}\n").contains("unknown field"));
        assert!(bad("[x]\nmodel = \"krea2\"\nset = { a = 1 }\ndefaults = { a = 2 }\n").contains("both"));
        assert!(bad("[\"x-{profile}\"]\nmodel = \"krea2\"\n").contains("for-each"));
        assert!(bad("[x]\nmodel = \"krea2\"\nfor-each = \"lora-profile\"\n").contains("{profile}"));
        assert!(bad("[\"x-{profile}\"]\nmodel = \"krea2\"\nfor-each = \"lora-profile\"\n").contains("lora-conf"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// `for-each = "lora-profile"`: one ID per `[MODEL:PROFILE]` of the model's lora.conf (its
    /// `lora-conf`, as the engine reads it), {profile} replaced, `skip` honoured, and a profile whose
    /// LoRA file is missing left out with a warning.
    #[test]
    fn config_routes_one_per_lora_profile() {
        let d = std::env::temp_dir().join(format!("rm-conf-prof-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("aux")).unwrap();
        std::fs::create_dir_all(d.join("loras")).unwrap();
        for f in ["a.safetensors", "b.safetensors"] {
            std::fs::write(d.join("loras").join(f), "").unwrap();
        }
        std::fs::write(
            d.join("aux/lora.conf"),
            "[krea2]\na = a.safetensors\nb = b.safetensors\ngone = missing.safetensors\n\
             [krea2:zeta]\na = 1\n[krea2:base]\n[krea2:alpha]\nb = 0.5\n[krea2:gone]\ngone = 1\n\
             [other]\na = x.safetensors\n[other:p]\na = 1\n",
        )
        .unwrap();
        std::fs::write(
            d.join("routes.toml"),
            "[\"k-{profile}\"]\nmodel = \"krea2\"\nfor-each = \"lora-profile\"\nskip = [\"base\"]\n\
             name = \"K {profile}\"\ndefaults = { lora_profile = \"{profile}\", nested = { tag = \"{profile}!\" } }\n",
        )
        .unwrap();
        let text = "[image]\nlora-dir = loras\n[model:krea2]\nuse = image\nlora-conf = aux/lora.conf\n\
                    [manager]\nroutes = routes.toml\n";
        let c = load_text(&d.join("radiance.conf"), text).unwrap();
        let ids: Vec<&str> = c.routes.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, ["k-zeta", "k-alpha"]);   // the profiles file's order; base skipped, gone left out
        assert_eq!(c.routes[1].1.name, "K alpha");
        assert_eq!(c.routes[1].1.params["lora_profile?"], "alpha");
        assert_eq!(c.routes[1].1.params["nested?"], serde_json::json!({"tag": "alpha!"}));
        assert_eq!(c.warnings.len(), 1);
        assert!(c.warnings[0].contains("k-gone left out") && c.warnings[0].contains("missing.safetensors"));
        // A stack naming a LoRA its model does not have refuses the configuration, as the engine does.
        std::fs::write(d.join("aux/lora.conf"), "[krea2]\na = a.safetensors\n[krea2:p]\nzzz = 1\n").unwrap();
        assert!(load_text(&d.join("radiance.conf"), text).unwrap_err().contains("not one of [krea2]'s LoRAs"));
        std::fs::write(d.join("aux/lora.conf"), "[krea2]\na = a.safetensors\n[krea2:zeta]\na = 1\n[krea2:base]\n").unwrap();
        std::fs::write(d.join("routes.toml"), "[\"k-{profile}\"]\nmodel = \"krea2\"\nfor-each = \"lora-profile\"\nskip = [\"nope\"]\n")
            .unwrap();
        assert!(load_text(&d.join("radiance.conf"), text).unwrap_err().contains("skip names 'nope'"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// radiance.defaults.conf carries `--print-defaults` verbatim (config_test checks the engine's
    /// part the same way).
    #[test]
    fn config_defaults_reference_file_lists_every_manager_option() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../radiance.defaults.conf");
        let text = std::fs::read_to_string(path).unwrap();
        assert!(
            text.contains(&print_defaults()),
            "radiance.defaults.conf's [manager] part differs from radiance-manager --print-defaults: \
             run scripts/gen-defaults-conf.py"
        );
    }

    #[test]
    fn config_the_live_radiance_conf_loads() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../radiance.conf");
        let c = load(Path::new(path)).map_err(|e| e.to_string());
        // The key file is not in the tree; only its absence may fail.
        if let Err(e) = &c {
            assert!(e.contains("api-keys-file"), "{e}");
        }
    }
}
