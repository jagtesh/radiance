//! Pure request logic (docs/MANAGER.md §4): which worker an ID names, a preset's rewrite of a JSON
//! or multipart body, the API key check, and which paths are refused or must not start a worker.

use crate::config::{Config, Route};
use base64::Engine as _;
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// What a public ID resolves to.
#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    /// The worker (its served name).
    pub model: String,
    /// A parameter set's params, for a preset ID.
    pub params: Option<Map<String, Value>>,
    pub kind: IdKind,
    /// A route's own /v1/models name and description (empty: none; a model's are its
    /// [manager:NAME] display-name and description) and whether it is listed.
    pub name: String,
    pub description: String,
    pub listed: bool,
    /// The worker an MCP call asking quality "high" goes to instead (`high-quality` of the model's
    /// [manager:NAME]); None: the model has none.
    pub high_quality: Option<String>,
}

impl Target {
    /// The target of a request the MCP tools sent with quality "high" (`high`): the model's
    /// high-quality worker if it has one. Nothing in a request body selects it: `high` is the
    /// in-process caller's flag (server::inference_body), so a client's or a route's OpenAI
    /// `quality` field still reaches the engine with its own meaning.
    pub fn for_quality(mut self, high: bool) -> Target {
        if high {
            if let Some(hq) = self.high_quality.take() {
                self.model = hq;
            }
        }
        self
    }

    pub fn is_image_edit_preset(&self) -> bool {
        matches!(
            self.params.as_ref().and_then(|p| p.get("mode")).and_then(Value::as_str),
            Some("identity_edit" | "enhance")
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum IdKind {
    Model,
    Alias,
    Preset,
}

#[derive(Debug, Clone, Default)]
pub struct Routes {
    pub ids: BTreeMap<String, Target>,
    /// The IDs in listing order: the models as radiance.conf has them, then the routes file's.
    pub order: Vec<String>,
}

impl Routes {
    pub fn new(cfg: &Config) -> Routes {
        let mut r = Routes::default();
        for m in &cfg.models {
            let t = Target { model: m.name.clone(), params: None, kind: IdKind::Model, name: String::new(),
                             description: String::new(), listed: true,
                             high_quality: cfg.high_quality(&m.name).map(String::from) };
            r.ids.insert(m.name.clone(), t);
            r.order.push(m.name.clone());
        }
        for (id, Route { model, params, name, description, listed }) in &cfg.routes {
            let (params, kind) =
                if params.is_empty() { (None, IdKind::Alias) } else { (Some(params.clone()), IdKind::Preset) };
            let t = Target { model: model.clone(), params, kind, name: name.clone(), description: description.clone(),
                             listed: *listed, high_quality: cfg.high_quality(model).map(String::from) };
            r.ids.insert(id.clone(), t);
            r.order.push(id.clone());
        }
        r
    }
    /// Every ID with its target, in listing order.
    pub fn in_order(&self) -> impl Iterator<Item = (&String, &Target)> {
        self.order.iter().filter_map(|id| self.ids.get_key_value(id))
    }
    pub fn resolve(&self, id: &str) -> Option<&Target> {
        self.ids.get(id)
    }
}

/// llama-swap's setParamsByID on a JSON object: a key is set, replacing what the client sent
/// (objects whole); `key?` is set only when the request has no `key`.
pub fn apply_params(body: &mut Map<String, Value>, params: &Map<String, Value>) {
    for (k, v) in params {
        if let Some(name) = k.strip_suffix('?') {
            if !body.contains_key(name) {
                body.insert(name.to_string(), v.clone());
            }
        } else {
            body.insert(k.clone(), v.clone());
        }
    }
}

/// Resolve the worker from the public ID, then use its served name as the request's `model`.
/// A preset can replace that name with an adapter served by the same worker. `high` (the MCP
/// tools' quality "high", never a body field) then moves the request to the model's high-quality
/// worker (Target::for_quality).
pub fn rewrite_json(body: &[u8], target_lookup: impl Fn(&str) -> Option<Target>, high: bool) -> JsonRoute {
    let Ok(Value::Object(mut obj)) = serde_json::from_slice::<Value>(body) else {
        return JsonRoute::NotJson;
    };
    let Some(id) = obj.get("model").and_then(Value::as_str).map(str::to_string) else {
        return JsonRoute::NoModel;
    };
    let Some(t) = target_lookup(&id) else { return JsonRoute::Unknown(id) };
    obj.insert("model".into(), Value::String(t.model.clone()));
    if let Some(p) = &t.params {
        apply_params(&mut obj, p);
    }
    // The MCP tools' quality "high" picks the model's high-quality worker; the request keeps
    // everything else the route gave it (its LoRA profile, its size).
    let base = t.model.clone();
    let t = t.for_quality(high);
    if t.model != base && obj.get("model").and_then(Value::as_str) == Some(base.as_str()) {
        obj.insert("model".into(), Value::String(t.model.clone()));
    }
    JsonRoute::Routed { id, target: t, body: serde_json::to_vec(&Value::Object(obj)).unwrap() }
}

#[derive(Debug)]
pub enum JsonRoute {
    NotJson,
    NoModel,
    Unknown(String),
    Routed { id: String, target: Target, body: Vec<u8> },
}

/// The boundary of a `multipart/form-data` content type.
pub fn multipart_boundary(content_type: &str) -> Option<String> {
    let mut it = content_type.split(';');
    if !it.next()?.trim().eq_ignore_ascii_case("multipart/form-data") {
        return None;
    }
    for p in it {
        let p = p.trim();
        if let Some((k, v)) = p.split_once('=') {
            if k.trim().eq_ignore_ascii_case("boundary") {
                let v = v.trim().trim_matches('"');
                if !v.is_empty() {
                    return Some(v.to_string());
                }
            }
        }
    }
    None
}

/// One part of a multipart body, as byte ranges into it.
#[derive(Debug, Clone)]
pub struct Part {
    pub name: String,
    pub filename: Option<String>,
    /// The whole part from its first header byte to the end of its content.
    pub start: usize,
    pub content: std::ops::Range<usize>,
}

fn find(h: &[u8], n: &[u8], from: usize) -> Option<usize> {
    if n.is_empty() || h.len() < n.len() {
        return None;
    }
    (from..=h.len() - n.len()).find(|&i| &h[i..i + n.len()] == n)
}

fn disposition_param(headers: &str, key: &str) -> Option<String> {
    for line in headers.split("\r\n") {
        let Some((k, v)) = line.split_once(':') else { continue };
        if !k.trim().eq_ignore_ascii_case("content-disposition") {
            continue;
        }
        for p in v.split(';').skip(1) {
            if let Some((pk, pv)) = p.trim().split_once('=') {
                if pk.trim().eq_ignore_ascii_case(key) {
                    return Some(pv.trim().trim_matches('"').to_string());
                }
            }
        }
    }
    None
}

/// The parts of a multipart body, and where its closing delimiter starts. None when malformed.
pub fn multipart_parts(body: &[u8], boundary: &str) -> Option<(Vec<Part>, usize)> {
    let delim = format!("--{boundary}");
    let d = delim.as_bytes();
    let mut at = find(body, d, 0)?;
    let mut parts = Vec::new();
    loop {
        let after = at + d.len();
        if body.get(after..after + 2) == Some(b"--") {
            return Some((parts, at));
        }
        let hstart = after + 2; // "\r\n"
        let hend = find(body, b"\r\n\r\n", hstart)?;
        let headers = std::str::from_utf8(&body[hstart..hend]).ok()?;
        let cstart = hend + 4;
        let next_delim = format!("\r\n--{boundary}");
        let cend = find(body, next_delim.as_bytes(), cstart)?;
        parts.push(Part {
            name: disposition_param(headers, "name").unwrap_or_default(),
            filename: disposition_param(headers, "filename"),
            start: hstart,
            content: cstart..cend,
        });
        at = cend + 2;
    }
}

/// A form field's value (not a file).
pub fn multipart_field(body: &[u8], boundary: &str, name: &str) -> Option<String> {
    let (parts, _) = multipart_parts(body, boundary)?;
    let p = parts.iter().find(|p| p.name == name && p.filename.is_none())?;
    String::from_utf8(body[p.content.clone()].to_vec()).ok()
}

/// The body with fields set: an existing field's value is replaced (unless only-if-absent), a
/// missing one is appended before the closing delimiter. Everything else is kept byte for byte.
pub fn multipart_set(body: &[u8], boundary: &str, sets: &[(String, String, bool)]) -> Option<Vec<u8>> {
    let (parts, close) = multipart_parts(body, boundary)?;
    let mut replace: Vec<(std::ops::Range<usize>, Vec<u8>)> = Vec::new();
    let mut append = Vec::new();
    for (name, value, only_absent) in sets {
        match parts.iter().find(|p| &p.name == name && p.filename.is_none()) {
            Some(p) if !only_absent => replace.push((p.content.clone(), value.as_bytes().to_vec())),
            Some(_) => {}
            None => {
                append.extend_from_slice(
                    format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n")
                        .as_bytes(),
                );
            }
        }
    }
    replace.sort_by_key(|r| r.0.start);
    let mut out = Vec::with_capacity(body.len() + append.len() + 64);
    let mut at = 0;
    for (r, v) in replace {
        out.extend_from_slice(&body[at..r.start]);
        out.extend_from_slice(&v);
        at = r.end;
    }
    out.extend_from_slice(&body[at..close]);
    out.extend_from_slice(&append);
    out.extend_from_slice(&body[close..]);
    Some(out)
}

/// A preset's params as multipart field sets: scalars only (a form carries strings).
pub fn params_as_fields(params: &Map<String, Value>) -> Vec<(String, String, bool)> {
    let mut out = Vec::new();
    for (k, v) in params {
        let (name, only_absent) = match k.strip_suffix('?') {
            Some(n) => (n.to_string(), true),
            None => (k.clone(), false),
        };
        let s = match v {
            Value::String(s) => s.clone(),
            Value::Bool(b) => b.to_string(),
            Value::Number(n) => n.to_string(),
            _ => continue,
        };
        out.push((name, s, only_absent));
    }
    out
}

/// The API key check: `Authorization: Bearer K`, `x-api-key: K`, or `Authorization: Basic` with K
/// as the password (or as the user when there is no password). No keys configured: open.
pub fn authorized(keys: &[String], authorization: Option<&str>, x_api_key: Option<&str>) -> bool {
    if keys.is_empty() {
        return true;
    }
    let ok = |k: &str| keys.iter().any(|x| ct_eq(x.as_bytes(), k.as_bytes()));
    if let Some(k) = x_api_key {
        if ok(k.trim()) {
            return true;
        }
    }
    let Some(a) = authorization else { return false };
    let a = a.trim();
    let (scheme, rest) = a.split_once(' ').unwrap_or((a, ""));
    let rest = rest.trim();
    if scheme.eq_ignore_ascii_case("bearer") {
        return ok(rest);
    }
    if scheme.eq_ignore_ascii_case("basic") {
        let Ok(raw) = base64::engine::general_purpose::STANDARD.decode(rest) else { return false };
        let Ok(s) = String::from_utf8(raw) else { return false };
        let (user, pass) = s.split_once(':').unwrap_or((&s, ""));
        return ok(if pass.is_empty() { user } else { pass });
    }
    false
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// `/upstream/{id}/{rest}`: the ID and the worker path (always starting with '/').
pub fn split_upstream(path: &str) -> Option<(String, String)> {
    let rest = path.strip_prefix("/upstream/")?;
    let (id, tail) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    if id.is_empty() {
        return None;
    }
    let id = percent_decode(id);
    Some((id, tail.to_string()))
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("zz"), 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// A path as the most lenient reader behind the manager could understand it: percent-decoded
/// until nothing changes (so `%2561` is `a`), `\` read as `/`, repeated slashes joined, `.` and
/// `..` resolved (never above the root). Used to decide, not to forward. `None`: an encoding
/// nested deeper than any honest client sends.
pub fn canonical_path(path: &str) -> Option<String> {
    let mut cur = path.to_string();
    let mut settled = false;
    for _ in 0..8 {
        let next = percent_decode(&cur);
        if next == cur {
            settled = true;
            break;
        }
        cur = next;
    }
    if !settled {
        return None;
    }
    let mut segs: Vec<&str> = Vec::new();
    for seg in cur.split(['/', '\\']) {
        match seg {
            "" | "." => {}
            ".." => {
                segs.pop();
            }
            s => segs.push(s),
        }
    }
    Some(format!("/{}", segs.join("/")))
}

/// Paths never proxied: the workers' loopback control endpoints (`/admin`, `/admin/...`), in any
/// spelling (audit 2026-11-16 §3.7: `//admin`, `/%61dmin`, `/admin%2Fmem`, `/x/../admin`). The
/// test is on the canonical path's first segment, without case and cut at anything a reader
/// could take as the end of the path.
pub fn is_admin(path: &str) -> bool {
    let Some(c) = canonical_path(path) else { return true };
    let first = c[1..].split('/').next().unwrap_or("");
    let first = first.split(['?', '#', ';']).next().unwrap_or("");
    let first = first.trim_matches(|ch: char| ch.is_whitespace() || ch.is_control());
    first.eq_ignore_ascii_case(crate::protocol::ROUTE_ADMIN_PREFIX.trim_matches('/'))
}

/// Worker paths that answer from a running worker only and never start one (llama-swap's
/// `upstream.ignorePaths`): 409 when it is stopped.
pub fn never_starts(worker_path: &str) -> bool {
    const STATIC: &[&str] = &[".js", ".json", ".css", ".png", ".gif", ".jpg", ".jpeg", ".ico", ".txt"];
    worker_path == "/server_info"
        || worker_path.starts_with("/internal/critic/")
        || STATIC.iter().any(|e| worker_path.ends_with(e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn routes() -> Routes {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("rm-routes-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(
            d.join("r.toml"),
            "[krea2-skye]\nmodel = \"krea2\"\ndefaults = { lora_profile = \"skye\" }\n\
             [radiance-swift-ftp-nothink]\nmodel = \"radiance-swift\"\n\
             set = { temperature = 0.7, chat_template_kwargs = { enable_thinking = false }, reasoning_effort = \"none\" }\n\
             [qwen-edit]\nmodel = \"qwen-image\"\n",
        )
        .unwrap();
        let c = crate::config::load_text(
            &d.join("radiance.conf"),
            "[model:radiance-swift]\n[model:krea2]\n[model:qwen-image]\n[manager]\nroutes = r.toml\n",
        )
        .unwrap();
        std::fs::remove_dir_all(&d).unwrap();
        Routes::new(&c)
    }

    #[test]
    fn routing_models_aliases_and_presets_name_their_worker() {
        let r = routes();
        assert_eq!(r.resolve("qwen-edit").unwrap().model, "qwen-image");
        assert_eq!(r.resolve("qwen-edit").unwrap().kind, IdKind::Alias);
        assert_eq!(r.resolve("krea2-skye").unwrap().model, "krea2");
        assert_eq!(r.resolve("radiance-swift").unwrap().kind, IdKind::Model);
        assert!(r.resolve("radiance/radiance-swift").is_none());
        // Listing order: the models as radiance.conf has them, then the routes file's.
        let order: Vec<&str> = r.in_order().map(|(id, _)| id.as_str()).collect();
        assert_eq!(order, ["radiance-swift", "krea2", "qwen-image", "krea2-skye", "radiance-swift-ftp-nothink", "qwen-edit"]);
    }

    #[test]
    fn routing_json_body_gets_the_served_name_and_the_preset() {
        let r = routes();
        let look = |id: &str| r.resolve(id).cloned();
        let body = br#"{"model":"radiance-swift-ftp-nothink","temperature":1.3,"chat_template_kwargs":{"x":1},"seed":4}"#;
        let JsonRoute::Routed { id, target, body } = rewrite_json(body, look, false) else { panic!() };
        assert_eq!(id, "radiance-swift-ftp-nothink");
        assert_eq!(target.model, "radiance-swift");
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["model"], "radiance-swift");
        assert_eq!(v["temperature"], 0.7);
        assert_eq!(v["chat_template_kwargs"], serde_json::json!({"enable_thinking": false}));
        assert_eq!(v["reasoning_effort"], "none");
        assert_eq!(v["seed"], 4);
        // `key?`: set only when absent.
        let JsonRoute::Routed { body, .. } = rewrite_json(br#"{"model":"krea2-skye","prompt":"p"}"#, look, false) else { panic!() };
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!((v["model"].as_str(), v["lora_profile"].as_str()), (Some("krea2"), Some("skye")));
        let JsonRoute::Routed { body, .. } =
            rewrite_json(br#"{"model":"krea2-skye","lora_profile":"edit"}"#, look, false) else { panic!() };
        assert_eq!(serde_json::from_slice::<Value>(&body).unwrap()["lora_profile"], "edit");
        // An alias: the name only.
        let JsonRoute::Routed { body, .. } = rewrite_json(br#"{"model":"qwen-edit","n":1}"#, look, false) else { panic!() };
        assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(), serde_json::json!({"model":"qwen-image","n":1}));
        assert!(matches!(rewrite_json(br#"{"model":"nope"}"#, look, false), JsonRoute::Unknown(m) if m == "nope"));
        assert!(matches!(rewrite_json(br#"{"prompt":"x"}"#, look, false), JsonRoute::NoModel));
        assert!(matches!(rewrite_json(b"[1]", look, false), JsonRoute::NotJson));
        assert!(matches!(rewrite_json(b"", look, false), JsonRoute::NotJson));
    }

    /// `high-quality`: the MCP tools' flag moves a request to the model's variant after the
    /// route's fields, which it keeps; a body's OpenAI `quality`, the client's or a route's, never
    /// does; a model without a variant is left alone.
    #[test]
    fn routing_only_the_flag_picks_the_high_quality_worker_after_the_route() {
        let d = std::env::temp_dir().join(format!("rm-routes-hq-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(
            d.join("r.toml"),
            "[krea2-skye]\nmodel = \"krea2\"\ndefaults = { lora_profile = \"skye\" }\n\
             [krea2-mid]\nmodel = \"krea2\"\nset = { size = \"1536x1536\" }\n\
             [krea2-best]\nmodel = \"krea2\"\nset = { quality = \"high\" }\n\
             [qwen-edit]\nmodel = \"qwen-image\"\n",
        )
        .unwrap();
        let c = crate::config::load_text(
            &d.join("radiance.conf"),
            "[model:krea2]\n[model:krea2-hq]\n[model:qwen-image]\n[manager:krea2]\nhigh-quality = krea2-hq\n\
             [manager]\nroutes = r.toml\n",
        )
        .unwrap();
        std::fs::remove_dir_all(&d).unwrap();
        let r = Routes::new(&c);
        let look = |id: &str| r.resolve(id).cloned();
        let route = |body: &[u8], high: bool| {
            let JsonRoute::Routed { target, body, .. } = rewrite_json(body, look, high) else { panic!() };
            (target.model, serde_json::from_slice::<Value>(&body).unwrap())
        };
        let (w, v) = route(br#"{"model":"krea2","prompt":"p"}"#, true);
        assert_eq!((w.as_str(), v["model"].as_str()), ("krea2-hq", Some("krea2-hq")));
        assert!(v.get("quality").is_none());
        // A profile route's defaults and a size route's set reach the variant.
        let (w, v) = route(br#"{"model":"krea2-skye","prompt":"p"}"#, true);
        assert_eq!((w.as_str(), v["lora_profile"].as_str()), ("krea2-hq", Some("skye")));
        let (w, v) = route(br#"{"model":"krea2-mid","prompt":"p","size":"64x64"}"#, true);
        assert_eq!((w.as_str(), v["size"].as_str()), ("krea2-hq", Some("1536x1536")));
        // A body's quality is OpenAI's, passed on as it was, whoever set it.
        for q in [r#""high""#, r#""hd""#, r#""standard""#, "null"] {
            let b = format!(r#"{{"model":"krea2-skye","prompt":"p","quality":{q}}}"#);
            let (w, v) = route(b.as_bytes(), false);
            assert_eq!(w, "krea2", "{q}");
            assert_eq!(v["quality"].to_string(), q);
        }
        let (w, v) = route(br#"{"model":"krea2-best","prompt":"p"}"#, false);
        assert_eq!((w.as_str(), v["quality"].as_str()), ("krea2", Some("high")));
        assert_eq!(route(br#"{"model":"krea2","prompt":"p","_high_quality":true,"high_quality":true}"#, false).0, "krea2");
        // A model without a variant: the flag does nothing.
        assert_eq!(route(br#"{"model":"qwen-edit","prompt":"p"}"#, true).0, "qwen-image");
        // The variant by its exact ID, unlisted but routed.
        let hq = r.resolve("krea2-hq").unwrap();
        assert_eq!((hq.model.as_str(), hq.high_quality.as_deref()), ("krea2-hq", None));
        assert_eq!(route(br#"{"model":"krea2-hq","prompt":"p"}"#, false).0, "krea2-hq");
        assert!(!c.model("krea2-hq").unwrap().opts.on("listed"));
    }

    #[test]
    fn swift_pi_selects_the_adapter_and_forces_thinking_off() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let cfg = crate::config::load(&root.join("radiance.conf")).unwrap();
        let routes = Routes::new(&cfg);
        let body = br#"{"model":"radiance-swift-pi","enable_thinking":true,"reasoning_effort":"high",
            "chat_template_kwargs":{"enable_thinking":true},"thinking":{"type":"adaptive"},
            "reasoning":{"effort":"high"}}"#;
        let JsonRoute::Routed { target, body, .. } = rewrite_json(body, |id| routes.resolve(id).cloned(), false)
            else { panic!() };
        assert_eq!(target.model, "radiance-swift");
        let request: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(request["model"], "radiance-swift-pi");
        assert_eq!(request["enable_thinking"], false);
        assert_eq!(request["reasoning_effort"], "none");
        assert_eq!(request["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(request["thinking"]["type"], "disabled");
        assert_eq!(request["reasoning"]["effort"], "none");
        assert_eq!(request["temperature"], 0.8);
        assert_eq!(request["top_p"], 1.0);
    }

    fn form(boundary: &str) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nqwen-edit\r\n").as_bytes());
        b.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n").as_bytes(),
        );
        b.extend_from_slice(&[0u8, 1, 2, 13, 10, 45, 45, 255]); // binary, with CRLF and "--" inside
        b.extend_from_slice(format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nmake it red\r\n--{boundary}--\r\n").as_bytes());
        b
    }

    #[test]
    fn routing_multipart_model_field_is_read_and_rewritten_byte_for_byte_elsewhere() {
        let ct = "multipart/form-data; boundary=\"XyZ123\"";
        let bnd = multipart_boundary(ct).unwrap();
        assert_eq!(bnd, "XyZ123");
        assert!(multipart_boundary("application/json").is_none());
        let body = form(&bnd);
        assert_eq!(multipart_field(&body, &bnd, "model").as_deref(), Some("qwen-edit"));
        assert_eq!(multipart_field(&body, &bnd, "prompt").as_deref(), Some("make it red"));
        assert!(multipart_field(&body, &bnd, "image[]").is_none()); // a file, not a field
        let out = multipart_set(
            &body,
            &bnd,
            &[("model".into(), "qwen-image".into(), false), ("lora_profile".into(), "skye".into(), true),
              ("prompt".into(), "ignored".into(), true)],
        )
        .unwrap();
        assert_eq!(multipart_field(&out, &bnd, "model").as_deref(), Some("qwen-image"));
        assert_eq!(multipart_field(&out, &bnd, "lora_profile").as_deref(), Some("skye"));
        assert_eq!(multipart_field(&out, &bnd, "prompt").as_deref(), Some("make it red"));
        let (parts, _) = multipart_parts(&out, &bnd).unwrap();
        let img = parts.iter().find(|p| p.name == "image[]").unwrap();
        assert_eq!(&out[img.content.clone()], &[0u8, 1, 2, 13, 10, 45, 45, 255]);
        assert!(out.ends_with(b"--XyZ123--\r\n"));
        assert!(multipart_parts(b"garbage", &bnd).is_none());
    }

    #[test]
    fn routing_preset_scalars_become_form_fields() {
        let p: Map<String, Value> =
            serde_json::from_str(r#"{"lora_profile?":"skye","steps":8,"hd":true,"obj":{"a":1}}"#).unwrap();
        let f = params_as_fields(&p);
        assert!(f.contains(&("lora_profile".into(), "skye".into(), true)));
        assert!(f.contains(&("steps".into(), "8".into(), false)));
        assert!(f.contains(&("hd".into(), "true".into(), false)));
        assert_eq!(f.len(), 3);
    }

    #[test]
    fn auth_bearer_x_api_key_and_basic() {
        let keys = vec!["sekrit".to_string()];
        assert!(authorized(&[], None, None));
        assert!(authorized(&keys, Some("Bearer sekrit"), None));
        assert!(authorized(&keys, Some("bearer  sekrit "), None));
        assert!(!authorized(&keys, Some("Bearer sekri"), None));
        assert!(!authorized(&keys, None, None));
        assert!(authorized(&keys, None, Some("sekrit")));
        let b = base64::engine::general_purpose::STANDARD.encode("user:sekrit");
        assert!(authorized(&keys, Some(&format!("Basic {b}")), None));
        let b = base64::engine::general_purpose::STANDARD.encode("sekrit");
        assert!(authorized(&keys, Some(&format!("Basic {b}")), None));
        assert!(!authorized(&keys, Some("Basic !!!"), None));
        assert!(!authorized(&keys, Some("Token sekrit"), None));
    }

    #[test]
    fn routing_upstream_paths_admin_refusal_and_paths_that_never_start() {
        assert_eq!(split_upstream("/upstream/qwen-edit/v1/images/edits"), Some(("qwen-edit".into(), "/v1/images/edits".into())));
        assert_eq!(split_upstream("/upstream/radiance-swift"), Some(("radiance-swift".into(), "/".into())));
        assert_eq!(split_upstream("/upstream/a%2Fb/health"), Some(("a/b".into(), "/health".into())));
        assert_eq!(split_upstream("/upstream//x"), None);
        assert_eq!(split_upstream("/v1/models"), None);
        assert!(is_admin("/admin/mem") && is_admin("/admin/mem/park") && !is_admin("/administrator"));
        for p in ["//admin/mem", "/%61dmin/mem", "/admin%2Fmem", "/%2561dmin", "/x/../admin", "/./admin/", "/ADMIN/mem",
                  "/admin%3Fx", "/admin%00/mem", "/a\\..\\admin\\mem", "/admin", "/%252561dmin/mem"] {
            assert!(is_admin(p), "{p}");
        }
        for p in ["/v1/admin/mem", "/administrator", "/health", "/v1/chat/completions", "/admin-ui", "/"] {
            assert!(!is_admin(p), "{p}");
        }
        assert_eq!(canonical_path("/v1//../admin/./mem").as_deref(), Some("/admin/mem"));
        assert_eq!(canonical_path("/../../x").as_deref(), Some("/x"));
        assert!(never_starts("/server_info") && never_starts("/internal/critic/x") && never_starts("/ui/app.js"));
        assert!(!never_starts("/v1/chat/completions") && !never_starts("/health") && !never_starts("/capacity"));
        let _ = Path::new("/");
    }
}
