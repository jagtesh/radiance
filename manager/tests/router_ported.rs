//! The router behaviours llama-swap's tests checked (tests/inference, deleted with llama-swap),
//! against radiance manager and fake workers (src/bin/fake_worker.rs). No GPU.
//!
//! | llama-swap test (tests/inference)                          | here                                                     |
//! |------------------------------------------------------------|----------------------------------------------------------|
//! | test_matrix: the deployed matrix is one co-resident set;    | co_resident_models_never_stop_each_other                 |
//! |   requesting image models never stops the text model        |                                                          |
//! | test_matrix / test_inference_mode: the command is           | the_worker_is_the_radiance_beside_the_manager_with_...   |
//! |   build/bin/radiance, ${PORT} and env reach the process     |                                                          |
//! | test_radiance_metadata: an alias reaches its engine with    | an_alias_reaches_its_model_with_the_body_unchanged_...   |
//! |   the body unchanged but the name; setParamsByID ...        |                                                          |
//! | test_radiance_metadata: context_length discovered from the  | model_cards_carry_the_engines_context_length             |
//! |   engine's max_model_len, on aliases too                    |                                                          |
//! | test_radiance_metadata: the discovered metadata survives a  | context_length_survives_a_manager_restart_without_...    |
//! |   router restart without starting an engine                 |                                                          |
//! | test_matrix: concurrencyLimit admits that many at once and  | the_limit_admits_that_many_at_once_and_refuses_...       |
//! |   answers 429 with Retry-After past it                      |                                                          |
//! | test_inference_mode / test_radiance_profiles: the router    | the_limit_is_the_engines_queue_plus_waiting_...          |
//! |   limit is the engine's queued + waiting, auto = 8 x seqs   |                                                          |
//! | test_inference_mode text mode, disabled profiles            | disabled_hidden_and_start_on_demand_models               |
//! | test_radiance_profiles: an invalid profile fails at         | check_refuses_a_configuration_a_worker_cannot_resolve    |
//! |   generation; every catalog model renders                   |                                                          |
//!
//! The rest are e2e.rs: presets set / set-if-absent and on forms, /admin never proxied, /running.

use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const KEY: &str = "ported-key-456";

/// 16 loopback ports of its own per manager, apart from e2e.rs's range.
fn port_block() -> u16 {
    use std::sync::atomic::{AtomicU16, Ordering};
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let base = 22000 + (std::process::id() % 300) as u16 * 32;
    loop {
        let p = 22000 + (base - 22000 + NEXT.fetch_add(16, Ordering::SeqCst)) % 9000;
        if std::net::TcpListener::bind(("127.0.0.1", p)).is_ok() && std::net::TcpListener::bind(("127.0.0.1", p + 1)).is_ok() {
            return p;
        }
    }
}

struct Resp {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

impl Resp {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|_| panic!("not JSON ({}): {}", self.status, String::from_utf8_lossy(&self.body)))
    }
}

fn dechunk(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < b.len() {
        let Some(nl) = b[at..].windows(2).position(|w| w == b"\r\n") else { break };
        let n = usize::from_str_radix(std::str::from_utf8(&b[at..at + nl]).unwrap().trim(), 16).unwrap_or(0);
        at += nl + 2;
        if n == 0 {
            break;
        }
        out.extend_from_slice(&b[at..at + n]);
        at += n + 2;
    }
    out
}

fn request(port: u16, method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) -> Resp {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap_or_else(|e| panic!("connect {path}: {e}"));
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: {}\r\n", body.len());
    for (k, v) in headers {
        req += &format!("{k}: {v}\r\n");
    }
    req += "\r\n";
    s.write_all(req.as_bytes()).unwrap();
    s.write_all(body).unwrap();
    let mut out = Vec::new();
    s.read_to_end(&mut out).unwrap();
    let split = out.windows(4).position(|w| w == b"\r\n\r\n").expect("a response head");
    let head = String::from_utf8_lossy(&out[..split]).to_string();
    let mut lines = head.split("\r\n");
    let status: u16 = lines.next().unwrap().split(' ').nth(1).unwrap().parse().unwrap();
    let mut h = HashMap::new();
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            h.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let raw = out[split + 4..].to_vec();
    let body = if h.get("transfer-encoding").is_some_and(|v| v.contains("chunked")) { dechunk(&raw) } else { raw };
    Resp { status, headers: h, body }
}

fn post_json(port: u16, path: &str, v: &Value) -> Resp {
    request(port, "POST", path, &[("Authorization", &format!("Bearer {KEY}")), ("Content-Type", "application/json")],
            v.to_string().as_bytes())
}

/// A manager's directory: its radiance.conf, keys and routes file.
struct Setup {
    dir: PathBuf,
    port: u16,
    manager: PathBuf,
    worker_binary: Option<PathBuf>,
}

impl Setup {
    fn new(tag: &str) -> Setup {
        let port = port_block();
        let dir = std::env::temp_dir().join(format!("rm-ported-{tag}-{}-{port}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("keys"), format!("{KEY}\n")).unwrap();
        std::fs::write(dir.join("routes.toml"), ROUTES).unwrap();
        Setup {
            dir,
            port,
            manager: PathBuf::from(env!("CARGO_BIN_EXE_radiance-manager")),
            worker_binary: Some(PathBuf::from(env!("CARGO_BIN_EXE_radiance-fake-worker"))),
        }
    }

    fn write_conf(&self, models: &str, manager_extra: &str) -> PathBuf {
        let wb = self.worker_binary.as_ref().map(|p| format!("worker-binary = {}\n", p.display())).unwrap_or_default();
        let conf = format!(
            "[global]\nmem-kv-save-dir = {kv}\n\n{models}\n[manager]\nlisten = 127.0.0.1:{port}\n{wb}\
             worker-port-base = {base}\napi-keys-file = keys\nroutes = routes.toml\nworker-health-poll-ms = 50\n\
             worker-stop-timeout-s = 5\nhot-cache = off\n{manager_extra}\n",
            kv = self.dir.join("kv").display(),
            port = self.port,
            base = self.port + 1,
        );
        let p = self.dir.join("radiance.conf");
        std::fs::write(&p, conf).unwrap();
        p
    }

    fn start(&self) -> Mgr {
        let log = self.dir.join(format!("manager-{}.log", rand_tag()));
        let child = Command::new(&self.manager)
            .arg("--config")
            .arg(self.dir.join("radiance.conf"))
            .stdout(Stdio::from(std::fs::File::create(&log).unwrap()))
            .stderr(Stdio::from(std::fs::File::create(log.with_extension("err")).unwrap()))
            .spawn()
            .unwrap();
        let m = Mgr { child: Some(child), port: self.port, log };
        let t0 = Instant::now();
        while !std::fs::read_to_string(&m.log).unwrap_or_default().contains("listening on") {
            assert!(t0.elapsed() < Duration::from_secs(10), "the manager did not listen: {}", m.logs());
            std::thread::sleep(Duration::from_millis(20));
        }
        m
    }
}

fn rand_tag() -> u128 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(1);
    N.fetch_add(1, Ordering::SeqCst) as u128
}

impl Drop for Setup {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

struct Mgr {
    child: Option<Child>,
    port: u16,
    log: PathBuf,
}

impl Mgr {
    fn logs(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default() + &std::fs::read_to_string(self.log.with_extension("err")).unwrap_or_default()
    }
    fn post(&self, path: &str, v: Value) -> Resp {
        post_json(self.port, path, &v)
    }
    fn get(&self, path: &str) -> Resp {
        request(self.port, "GET", path, &[("Authorization", &format!("Bearer {KEY}"))], b"")
    }
    fn control(&self, path: &str) -> Resp {
        request(self.port, "POST", path, &[], b"")
    }
    fn status(&self, model: &str) -> Value {
        let s = self.get("/manager/status").json();
        s["workers"].as_array().unwrap().iter().find(|w| w["model"] == model).cloned()
            .unwrap_or_else(|| panic!("{model} not in /manager/status: {s}"))
    }
    fn running(&self) -> Vec<String> {
        let mut v: Vec<String> = self.get("/running").json()["running"].as_array().unwrap().iter()
            .map(|r| r["model"].as_str().unwrap().to_string()).collect();
        v.sort();
        v
    }
    fn cards(&self) -> HashMap<String, Value> {
        self.get("/v1/models").json()["data"].as_array().unwrap().iter()
            .map(|c| (c["id"].as_str().unwrap().to_string(), c.clone())).collect()
    }
    fn wait_for(&self, what: &str, f: impl Fn(&Mgr) -> bool) {
        let t0 = Instant::now();
        while !f(self) {
            assert!(t0.elapsed() < Duration::from_secs(15), "timed out waiting for {what}\n{}", self.logs());
            std::thread::sleep(Duration::from_millis(50));
        }
    }
    fn stop(&mut self) {
        if let Some(mut c) = self.child.take() {
            unsafe { libc::kill(c.id() as i32, libc::SIGTERM) };
            let t0 = Instant::now();
            while c.try_wait().unwrap().is_none() {
                if t0.elapsed() > Duration::from_secs(20) {
                    let _ = c.kill();
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
}

impl Drop for Mgr {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The deployed shape in small: one text model, two image models, one with an alias.
const SHAPE: &str = "[model:swift]\nuse = text\nmax-queued-requests = 8\nmax-model-len = 8192\n\
                     [model:krea2]\nuse = image\n[model:qwen-image]\nuse = image\n\
                     [manager:qwen-image]\n";
/// The routes file every Setup writes (`routes = routes.toml`): SHAPE's parameter sets and alias.
const ROUTES: &str = "[krea2-skye]\nmodel = \"krea2\"\ndefaults = { lora_profile = \"skye\" }\n\
                      [swift-fixed]\nmodel = \"swift\"\nset = { temperature = 0.7 }\n\
                      [qwen-edit]\nmodel = \"qwen-image\"\n";

#[test]
fn co_resident_models_never_stop_each_other() {
    let s = Setup::new("coresident");
    s.write_conf(SHAPE, "");
    let m = s.start();
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "swift"})).status, 200);
    let swift_pid = m.status("swift")["pid"].clone();
    for id in ["krea2", "qwen-edit", "qwen-image", "krea2"] {
        let r = m.post("/v1/images/generations", json!({"model": id, "prompt": "x"}));
        assert_eq!(r.status, 200, "{id}: {}", String::from_utf8_lossy(&r.body));
    }
    // Requesting image models never stopped the text model, nor one image model the other.
    assert_eq!(m.running(), ["krea2", "qwen-image", "swift"], "{}", m.logs());
    for (name, starts) in [("swift", 1), ("krea2", 1), ("qwen-image", 1)] {
        assert_eq!(m.status(name)["starts"], starts, "{name}\n{}", m.logs());
    }
    assert_eq!(m.status("swift")["pid"], swift_pid);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "swift"})).status, 200);
    assert_eq!(m.status("swift")["pid"], swift_pid);
}

/// The one-binary rule (AGENTS.md): with no worker-binary set, a worker is the `radiance` beside
/// the manager, run directly (no wrapper), with RADIANCE_HOME beside bin/, its own port, the
/// settings file and its served name.
#[test]
fn the_worker_is_the_radiance_beside_the_manager_with_its_home_and_port() {
    let mut s = Setup::new("onebinary");
    let bin = s.dir.join("tree/bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::copy(env!("CARGO_BIN_EXE_radiance-manager"), bin.join("radiance-manager")).unwrap();
    std::fs::copy(env!("CARGO_BIN_EXE_radiance-fake-worker"), bin.join("radiance")).unwrap();
    s.manager = bin.join("radiance-manager");
    s.worker_binary = None;
    let conf = s.write_conf(SHAPE, "");
    let m = s.start();
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "swift"})).status, 200, "{}", m.logs());
    let st = m.get("/upstream/swift/fake/state").json();
    let run = m.get("/running").json();
    let swift = run["running"].as_array().unwrap().iter().find(|r| r["model"] == "swift").unwrap().clone();
    // The engine itself, not a launcher: the pid the manager reports is the process serving.
    assert_eq!(st["pid"], swift["pid"]);
    assert_eq!(Path::new(st["exe"].as_str().unwrap()), bin.join("radiance").canonicalize().unwrap());
    assert_eq!(st["radiance_home"], json!(s.dir.join("tree/radiance_home").to_string_lossy()));
    let args: Vec<String> = st["args"].as_array().unwrap().iter().map(|a| a.as_str().unwrap().to_string()).collect();
    let after = |f: &str| args.iter().position(|a| a == f).map(|i| args[i + 1].clone());
    let port = swift["proxy"].as_str().unwrap().rsplit(':').next().unwrap().to_string();
    assert_eq!(after("--port").as_deref(), Some(port.as_str()), "{args:?}");
    assert_eq!(after("--served-model-name").as_deref(), Some("swift"), "{args:?}");
    assert_eq!(after("--config").map(PathBuf::from), Some(conf), "{args:?}");
    assert_eq!(after("--host").as_deref(), Some("127.0.0.1"), "{args:?}");
    // And the status names that binary.
    let mgr = m.get("/manager/status").json()["manager"].clone();
    assert_eq!(Path::new(mgr["worker_binary"].as_str().unwrap()), bin.join("radiance"));
}

#[test]
fn an_alias_reaches_its_model_with_the_body_unchanged_but_the_name() {
    let s = Setup::new("alias");
    s.write_conf(SHAPE, "");
    let m = s.start();
    let body = json!({"model": "qwen-edit", "prompt": "a cup", "size": "512x512", "n": 1, "seed": 9,
                      "extra": {"nested": [1, 2, {"k": "v"}]}, "temperature": 0.25});
    let r = m.post("/v1/images/generations", body.clone());
    assert_eq!(r.status, 200);
    let mut want = body.clone();
    want["model"] = json!("qwen-image");
    assert_eq!(r.json()["received"], want);
    assert_eq!(r.headers["x-radiance-worker"], "qwen-image");
    // A preset's set-if-absent key reaches only the preset's requests, never the plain model's.
    let plain = m.post("/v1/images/generations", json!({"model": "krea2", "prompt": "x"}));
    assert_eq!(plain.json()["received"], json!({"model": "krea2", "prompt": "x"}));
    let skye = m.post("/v1/images/generations", json!({"model": "krea2-skye", "prompt": "x"}));
    assert_eq!(skye.json()["received"], json!({"model": "krea2", "prompt": "x", "lora_profile": "skye"}));
}

/// llama-swap read each engine's context length from its own /v1/models (max_model_len) once it
/// was ready and listed it as `context_length`; clients size their prompts from it.
#[test]
fn model_cards_carry_the_engines_context_length() {
    let s = Setup::new("ctx");
    std::fs::write(s.dir.join("ctx.toml"), format!("{ROUTES}[glimmer-alias]\nmodel = \"glimmer\"\n")).unwrap();
    s.write_conf(&(SHAPE.to_string() + "[model:glimmer]\nuse = text\nmax-model-len = 4096\n"), "routes = ctx.toml\n");
    let m = s.start();
    // Unknown before the engine ever ran: not guessed.
    assert!(m.cards()["swift"].get("context_length").is_none(), "{:?}", m.cards()["swift"]);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "swift-fixed"})).status, 200);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "glimmer-alias"})).status, 200);
    m.wait_for("the context lengths", |m| {
        let c = m.cards();
        c["swift"].get("context_length").is_some() && c["glimmer"].get("context_length").is_some()
    });
    let c = m.cards();
    assert_eq!(c["swift"]["context_length"], 8192);
    assert_eq!(c["swift-fixed"]["context_length"], 8192);
    assert_eq!(c["glimmer"]["context_length"], 4096);
    assert_eq!(c["glimmer-alias"]["context_length"], 4096);
    assert_eq!(m.get("/v1/models/glimmer-alias").json()["context_length"], 4096);
    // An engine that never ran has none.
    assert!(c["krea2"].get("context_length").is_none());
}

#[test]
fn context_length_survives_a_manager_restart_without_starting_a_worker() {
    let s = Setup::new("ctxkeep");
    s.write_conf(SHAPE, "model-meta-file = model-meta.json\n");
    {
        let m = s.start();
        assert_eq!(m.post("/v1/chat/completions", json!({"model": "swift"})).status, 200);
        m.wait_for("swift's context length", |m| m.cards()["swift"].get("context_length").is_some());
    }
    let m = s.start();
    assert_eq!(m.running(), Vec::<String>::new());
    let c = m.cards();
    assert_eq!(c["swift"]["context_length"], 8192, "{}", m.logs());
    assert!(c["krea2"].get("context_length").is_none());
    for name in ["swift", "krea2", "qwen-image"] {
        assert_eq!(m.status(name)["starts"], 0, "{name} was started");
    }
}

/// `max-in-flight` (llama-swap's concurrencyLimit) admits that many at once, with no
/// serialising in the router, and answers 429 with Retry-After past it.
#[test]
fn the_limit_admits_that_many_at_once_and_refuses_the_rest_with_retry_after() {
    let s = Setup::new("limit");
    s.write_conf("[model:swift]\nmax-queued-requests = 64\n[manager:swift]\nmax-in-flight = 3\n", "routes =\nretry-after-429-s = 4\n");
    let m = s.start();
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "swift"})).status, 200);
    assert_eq!(m.status("swift")["limit"], 3);
    let port = m.port;
    let t0 = Instant::now();
    let hs: Vec<_> = (0..6)
        .map(|i| {
            std::thread::spawn(move || {
                // Staggered a little so the first three are in before the rest arrive.
                std::thread::sleep(Duration::from_millis(if i < 3 { 0 } else { 300 }));
                let r = post_json(port, "/v1/chat/completions", &json!({"model": "swift", "fake_delay_ms": 1500}));
                (r.status, r.headers.get("retry-after").cloned())
            })
        })
        .collect();
    let mut got: Vec<(u16, Option<String>)> = hs.into_iter().map(|h| h.join().unwrap()).collect();
    let took = t0.elapsed();
    got.sort();
    let statuses: Vec<u16> = got.iter().map(|g| g.0).collect();
    assert_eq!(statuses, [200, 200, 200, 429, 429, 429], "{}", m.logs());
    assert!(got.iter().filter(|g| g.0 == 429).all(|g| g.1.as_deref() == Some("4")), "{got:?}");
    // The three ran side by side: serialised they would take 4.5 s.
    assert!(took < Duration::from_millis(2800), "took {took:?}");
}

#[test]
fn the_limit_is_the_engines_queue_plus_waiting_and_auto_is_eight_per_sequence() {
    let s = Setup::new("enginelimit");
    s.write_conf(
        "[model:swift]\nmax-num-seqs = 12\nmax-queued-requests = 24\nmax-waiting-requests = 32\n\
         [model:krea2]\nmax-num-seqs = 2\nmax-queued-requests = auto\nmax-waiting-requests = 3\n",
        "routes =\n",
    );
    let m = s.start();
    assert_eq!(m.status("swift")["limit"], 56);
    assert_eq!(m.status("krea2")["limit"], 19);
}

/// llama-swap's text-only mode and disabled profiles: `enabled = off` is not served at all,
/// `listed = off` routes but is not listed, `start-requests = off` never starts on a request.
#[test]
fn disabled_hidden_and_start_on_demand_models() {
    let s = Setup::new("enabled");
    s.write_conf(
        "[model:swift]\n[model:krea2]\n[manager:krea2]\nenabled = off\n[model:hidden]\n[manager:hidden]\nlisted = off\n\
         [model:manual]\n[manager:manual]\nstart-requests = off\n",
        "routes =\n",
    );
    let m = s.start();
    let c = m.cards();
    assert!(c.contains_key("swift") && c.contains_key("manual"), "{c:?}");
    assert!(!c.contains_key("krea2") && !c.contains_key("hidden"), "{c:?}");
    assert_eq!(m.post("/v1/images/generations", json!({"model": "krea2"})).status, 404);
    assert!(m.get("/manager/status").json()["workers"].as_array().unwrap().iter().all(|w| w["model"] != "krea2"));
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "hidden"})).status, 200);
    let r = m.post("/v1/chat/completions", json!({"model": "manual"}));
    assert_eq!(r.status, 503, "{}", String::from_utf8_lossy(&r.body));
    assert_eq!(m.status("manual")["state"], "stopped");
    assert_eq!(m.control("/manager/start?model=manual").status, 200);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "manual"})).status, 200);
}

/// `--check`: the configuration loads and every worker resolves through the engine, or it fails
/// naming what does not (the unit's ExecStartPre).
#[test]
fn check_refuses_a_configuration_a_worker_cannot_resolve() {
    let s = Setup::new("check");
    let conf = s.write_conf(SHAPE, "");
    let run = |c: &Path| Command::new(env!("CARGO_BIN_EXE_radiance-manager")).arg("--config").arg(c).arg("--check").output().unwrap();
    let ok = run(&conf);
    let out = String::from_utf8_lossy(&ok.stdout).to_string();
    assert!(ok.status.success(), "{out}{}", String::from_utf8_lossy(&ok.stderr));
    for name in ["swift", "krea2", "qwen-image"] {
        assert!(out.lines().any(|l| l.starts_with(name) && l.contains("ok, limit")), "{out}");
    }
    let bad = s.write_conf(&(SHAPE.to_string() + "[model:broken]\nbad-option = 1\n"), "");
    let r = run(&bad);
    let out = String::from_utf8_lossy(&r.stdout).to_string() + &String::from_utf8_lossy(&r.stderr);
    assert!(!r.status.success(), "{out}");
    assert!(out.lines().any(|l| l.starts_with("broken") && l.contains("bad-option")), "{out}");
    let typo = s.write_conf(SHAPE, "max-in-flite = 3\n");
    let r = run(&typo);
    assert!(!r.status.success());
    assert!(String::from_utf8_lossy(&r.stderr).contains("max-in-flite"), "{}", String::from_utf8_lossy(&r.stderr));
}

/// `high-quality` (docs/MANAGER.md §3.3): the variant is a worker of its own that only quality
/// "high" starts, never listed (nor in the MCP tools), reached through every route of its model
/// with the route's fields, on JSON, forms and MCP alike; a model without one is left alone.
#[test]
fn quality_high_reaches_the_unlisted_variant_through_the_models_routes() {
    let s = Setup::new("hq");
    s.write_conf(
        &(SHAPE.to_string()
            + "[model:krea2-hq]\nuse = image\nuse = model:krea2\n\
               [manager:krea2]\nhigh-quality = krea2-hq\ncapabilities-in = text,image\ncapabilities-out = image\n\
               [manager:qwen-image]\ncapabilities-in = text,image\ncapabilities-out = image\n"),
        "mcp-default-image = krea2\nmcp-default-edit = krea2\n",
    );
    let m = s.start();
    let c = m.cards();
    assert!(c.contains_key("krea2") && c.contains_key("krea2-skye") && !c.contains_key("krea2-hq"), "{c:?}");
    assert_eq!(m.get("/v1/models/krea2-hq").status, 404);
    let mcp = |v: Value| {
        request(m.port, "POST", "/mcp", &[("Authorization", &format!("Bearer {KEY}")), ("Content-Type", "application/json")],
                v.to_string().as_bytes()).json()
    };
    let tools = mcp(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
    let generate = &tools["result"]["tools"][0]["inputSchema"]["properties"];
    let ids: Vec<&str> = generate["model"]["enum"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(ids, ["krea2", "qwen-image", "krea2-skye", "qwen-edit"]);
    let q = generate["quality"]["description"].as_str().unwrap();
    assert!(q.contains("krea2, krea2-skye") && !q.contains("qwen"), "{q}");
    // Nothing started it.
    assert_eq!(m.post("/v1/images/generations", json!({"model": "krea2", "prompt": "x"})).headers["x-radiance-worker"], "krea2");
    assert_eq!(m.status("krea2-hq")["starts"], 0);

    // A profile route and quality high: the variant, with the route's LoRA profile.
    let r = m.post("/v1/images/generations", json!({"model": "krea2-skye", "prompt": "x", "quality": "high"}));
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    assert_eq!(r.headers["x-radiance-worker"], "krea2-hq");
    assert_eq!(r.json()["received"], json!({"model": "krea2-hq", "prompt": "x", "quality": "high", "lora_profile": "skye"}));
    assert_eq!(m.status("krea2-hq")["starts"], 1);
    // Its exact ID, for testing.
    assert_eq!(m.post("/v1/images/generations", json!({"model": "krea2-hq", "prompt": "x"})).headers["x-radiance-worker"], "krea2-hq");
    // A model without a variant keeps the request, the field passed on.
    let r = m.post("/v1/images/generations", json!({"model": "qwen-edit", "prompt": "x", "quality": "high"}));
    assert_eq!(r.headers["x-radiance-worker"], "qwen-image");
    assert_eq!(r.json()["received"]["quality"], "high");

    // A form: the same.
    let bnd = "----radhq";
    let form = |fields: &[(&str, &str)]| {
        let mut b = String::new();
        for (k, v) in fields {
            b += &format!("--{bnd}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n");
        }
        b + &format!("--{bnd}--\r\n")
    };
    let ct = format!("multipart/form-data; boundary={bnd}");
    let edit = |fields: &[(&str, &str)]| {
        request(m.port, "POST", "/v1/images/edits", &[("Authorization", &format!("Bearer {KEY}")), ("Content-Type", &ct)],
                form(fields).as_bytes())
    };
    let r = edit(&[("model", "krea2-skye"), ("prompt", "x"), ("quality", "high")]);
    assert_eq!(r.headers["x-radiance-worker"], "krea2-hq");
    assert_eq!((r.json()["fields"]["model"].as_str(), r.json()["fields"]["lora_profile"].as_str()), (Some("krea2-hq"), Some("skye")));
    let r = edit(&[("model", "krea2-skye"), ("prompt", "x"), ("quality", "standard")]);
    assert_eq!(r.headers["x-radiance-worker"], "krea2");

    // MCP: the quality argument reaches the manager's routing.
    let starts = m.status("krea2-hq")["starts"].clone();
    m.control("/manager/stop?model=krea2-hq");
    m.wait_for("krea2-hq stopped", |m| m.status("krea2-hq")["state"] == "stopped");
    mcp(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
               "params": {"name": "generate_image", "arguments": {"prompt": "x", "model": "krea2-skye", "quality": "high"}}}));
    assert_eq!(m.status("krea2-hq")["starts"], starts.as_u64().unwrap() + 1, "{}", m.logs());
}

#[test]
fn experiment_revisions_survive_races_artifact_failures_and_restart() {
    const API: &str = "/v1/experiments";
    let mut setup = Setup::new("experiment");
    let manager_path = setup.dir.join("radiance-manager");
    std::fs::copy(&setup.manager, &manager_path).unwrap();
    setup.manager = manager_path.clone();
    let worker_path = setup.dir.join("radiance");
    std::fs::copy(setup.worker_binary.as_ref().unwrap(), &worker_path).unwrap();
    setup.worker_binary = Some(worker_path.clone());
    let binary_sha256 = |path: &Path| {
        let bytes = std::fs::read(path).unwrap();
        ring::digest::digest(&ring::digest::SHA256, &bytes).as_ref().iter()
            .map(|byte| format!("{byte:02x}")).collect::<String>()
    };
    let manager_sha256 = binary_sha256(&setup.manager);
    let engine_sha256 = binary_sha256(setup.worker_binary.as_deref().unwrap());
    let check_provenance = |manager: &Mgr, revision: &Value| {
        let provenance = &revision["provenance"];
        let generated_at = provenance["generated_at"].as_str().unwrap();
        assert_eq!(generated_at.len(), 24, "{generated_at}");
        assert_eq!(&generated_at[10..11], "T");
        assert!(generated_at.ends_with('Z'), "{generated_at}");
        assert_eq!(provenance["manager_sha256"], manager_sha256);
        assert_eq!(provenance["engine_sha256"], engine_sha256);
        for artifact in ["preview", "thumbnail"] {
            let response = manager.get(revision[artifact].as_str().unwrap());
            assert_eq!(response.status, 200);
            let decoder = png::Decoder::new(std::io::Cursor::new(response.body));
            let reader = decoder.read_info().unwrap();
            let chunks = &reader.info().uncompressed_latin1_text;
            for key in ["generated_at", "manager_sha256", "engine_sha256"] {
                let keyword = format!("radiance.{key}");
                let mut matches = chunks.iter().filter(|chunk| chunk.keyword == keyword);
                assert_eq!(matches.next().unwrap().text, provenance[key].as_str().unwrap());
                assert!(matches.next().is_none());
            }
        }
    };
    std::fs::write(setup.dir.join("routes.toml"), "").unwrap();
    for path in ["home/architectures", "home/kernels", "home/quantizers", "adapters"] {
        std::fs::create_dir_all(setup.dir.join(path)).unwrap();
    }
    for path in ["home/architectures/krea2.so", "model.rad", "adapters/test.safetensors"] {
        std::fs::write(setup.dir.join(path), b"fake fixture").unwrap();
    }
    let catalog = setup.dir.join("lora.conf");
    let write_weight = |weight| std::fs::write(&catalog,
        format!("[krea2]\nfixture = test.safetensors\n[krea2:demo]\nfixture = {weight}\n")).unwrap();
    write_weight(1.0);

    setup.write_conf(
        "[model:krea2]\nuse = image\nmodel = model.rad\nlora-profile = demo\nlora-dir = adapters\nlora-conf = lora.conf\nmax-queued-requests = 2\n",
        "radiance-home = home\nexperiment-store = experiments\n",
    );
    let mut manager = setup.start();
    assert_eq!(request(manager.port, "GET", &format!("{API}/options"), &[], b"").status, 401);
    assert_eq!(manager.get(API).headers["location"], format!("{API}/ui"));
    assert_eq!(manager.get(&format!("{API}/ui")).status, 200);
    let options = manager.get(&format!("{API}/options"));
    assert_eq!(options.status, 200, "{}", options.json());
    assert_eq!(options.json()["models"][0]["default_profile"], "demo");
    assert_eq!(manager.post("/upstream/krea2/admin/experiments/image", json!({})).status, 403);

    let create = json!({"model":"krea2","prompt":"red ceramic teapot","seed":100,"steps":3,
                        "idempotency_key":"create-fixture"});
    assert_eq!(manager.post(API, json!({"model":"krea2","prompt":"no key","seed":100})).status, 400);
    let started = manager.post(API, create.clone());
    assert_eq!(started.status, 200, "{}", started.json());
    let initial = started.json();
    let id = initial["id"].as_str().unwrap();
    let tree = format!("{API}/{id}");
    assert_eq!(initial["revisions"][0]["settings"]["adapters"][0]["weight"], 1.0);
    assert_eq!(initial["revisions"][0]["settings"]["opening_steps"], 2);
    let preview = initial["revisions"][0]["preview"].as_str().unwrap();
    let thumbnail = initial["revisions"][0]["thumbnail"].as_str().unwrap();
    assert_eq!(request(manager.port, "GET", preview, &[], b"").status, 401);
    assert_eq!(request(manager.port, "GET", thumbnail, &[], b"").status, 401);
    assert_eq!(manager.get(preview).headers["content-type"], "image/png");
    check_provenance(&manager, &initial["revisions"][0]);
    assert_eq!(manager.post(API, create.clone()).json()["head"], initial["head"]);

    // The qualification route must validate its dedicated store before every read or write.
    let test_api = format!("{API}/test-store");
    let run_id = "0123456789abcdef0123456789abcdef";
    let production = setup.dir.join("experiments");
    let live_manifest = production.join(id).join("tree.json");
    let live_snapshot = std::fs::read(&live_manifest).unwrap();
    let run = production.join(".test-runs").join(run_id);
    let test_request = |method: &str, path: &str, run: &str, body: &[u8]| {
        request(manager.port, method, path, &[
            ("Authorization", &format!("Bearer {KEY}")),
            ("Content-Type", "application/json"),
            ("X-Radiance-Experiment-Test-Run", run),
        ], body)
    };
    let create_bytes = create.to_string();
    let test_tree = format!("{test_api}/{id}");
    assert_eq!(manager.get(&test_tree).status, 400);
    assert_eq!(manager.post(&test_api, create.clone()).status, 400);
    for (run, status) in [("../..", 400), (run_id, 404)] {
        assert_eq!(test_request("GET", &test_tree, run, b"").status, status);
        assert_eq!(test_request("POST", &test_api, run, create_bytes.as_bytes()).status, status);
    }
    assert!(!run.exists());
    std::fs::create_dir(run.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&production, &run).unwrap();
    assert_eq!(test_request("GET", &test_tree, run_id, b"").status, 404);
    assert_eq!(test_request("POST", &test_api, run_id, create_bytes.as_bytes()).status, 404);
    std::fs::remove_file(&run).unwrap();
    std::fs::create_dir(&run).unwrap();
    assert_eq!(test_request("GET", &test_api, run_id, b"").json()["test_run"], run_id);
    assert_eq!(test_request("GET", &test_tree, run_id, b"").status, 404);
    assert_eq!(test_request("POST", API, run_id, create_bytes.as_bytes()).status, 400);
    let isolated = test_request("POST", &test_api, run_id, create_bytes.as_bytes());
    assert_eq!(isolated.status, 200, "{}", isolated.json());
    let isolated = isolated.json();
    let isolated_id = isolated["id"].as_str().unwrap();
    assert_ne!(isolated_id, id);
    assert!(run.join(isolated_id).join("tree.json").is_file());
    assert_eq!(manager.get(&format!("{API}/{isolated_id}")).status, 404);
    assert_eq!(test_request("POST", &test_api, run_id, create_bytes.as_bytes()).json()["head"], isolated["head"]);
    let artifact = isolated["revisions"][0]["preview"].as_str().unwrap().strip_prefix(API).unwrap();
    assert_eq!(test_request("GET", &format!("{test_api}{artifact}"), run_id, b"").status, 200);
    std::fs::remove_dir_all(&run).unwrap();
    assert_eq!(test_request("GET", &test_api, run_id, b"").status, 404);
    assert_eq!(std::fs::read(live_manifest).unwrap(), live_snapshot);

    let workspaces = format!("{API}/workspaces");
    assert_eq!(request(manager.port, "GET", &workspaces, &[], b"").status, 401);
    assert_eq!(manager.get(&workspaces).json()["workspaces"], json!([]));
    let named_request = json!({"idempotency_key":"fresh-board","name":"  Studio  "});
    let named = manager.post(&workspaces, named_request.clone()).json();
    assert_eq!(named["name"], "Studio");
    assert_eq!(manager.post(&workspaces, named_request).json()["id"], named["id"]);
    assert_eq!(manager.post(&workspaces, json!({"idempotency_key":"fresh-board","name":"Other"})).status, 409);
    assert_eq!(manager.post(&workspaces, json!({"idempotency_key":"bad-name","name":"  "})).status, 400);
    let workspace_request = json!({"idempotency_key":"canvas"});
    let workspace = manager.post(&workspaces, workspace_request.clone()).json();
    let board = format!("{workspaces}/{}", workspace["id"].as_str().unwrap());
    let entries = format!("{board}/trees");
    assert_eq!(workspace["trees"], json!([]));
    assert!(workspace["name"].as_str().unwrap().starts_with("Workspace "));
    let rename = format!("{board}/name");
    let name_request = json!({"idempotency_key":"name-board","name":"Glazes"});
    assert_eq!(manager.post(&rename, name_request.clone()).json()["name"], "Glazes");
    assert_eq!(manager.post(&rename, name_request).json()["name"], "Glazes");
    assert_eq!(manager.post(&rename, json!({"idempotency_key":"name-board","name":"Clays"})).status, 409);

    assert_eq!(request(manager.port, "GET", &board, &[], b"").status, 401);
    let attach = json!({"idempotency_key":"attach-existing","tree_id":id,"x":10,"y":20});
    assert_eq!(manager.post(&entries, attach.clone()).json()["command_tree"], id);
    assert_eq!(manager.post(&entries, attach.clone()).json()["trees"].as_array().unwrap().len(), 1);
    assert_eq!(manager.get(&workspaces).json()["workspaces"], json!([
        {"id":workspace["id"], "name":"Glazes", "tree_count":1},
        {"id":named["id"], "name":"Studio", "tree_count":0},
    ]));
    assert_eq!(manager.get(&format!("{workspaces}/{}", named["id"].as_str().unwrap())).json()["trees"], json!([]));
    let mut conflicting_attach = attach.clone();
    conflicting_attach["x"] = json!(0);
    assert_eq!(manager.post(&entries, conflicting_attach).status, 409);
    let placement = format!("{entries}/{id}/placement");
    let move_tree = json!({"idempotency_key":"move-existing","x":-200.5,"y":25});
    assert_eq!(manager.post(&placement, move_tree.clone()).json()["trees"][0]["x"], -200.5);
    assert_eq!(manager.post(&placement, move_tree).json()["trees"][0]["y"], 25.0);

    // Recreate the interval after the tree manifest committed and before the workspace did.
    let board_manifest = setup.dir.join("experiments").join("workspaces")
        .join(workspace["id"].as_str().unwrap()).join("workspace.json");
    let before_attach = std::fs::read(&board_manifest).unwrap();
    let board_tree = json!({"idempotency_key":"create-inside","from_tree":id,
                            "from_revision":initial["head"],"stack":"base"});
    let attached = manager.post(&entries, board_tree.clone()).json();
    let attached_id = attached["command_tree"].as_str().unwrap();
    let attached_tree = format!("{API}/{attached_id}");
    let created_inside = manager.get(&attached_tree).json();
    assert_eq!(created_inside["source"], json!({"tree":id,"revision":initial["head"]}));
    assert_eq!(attached["trees"][1]["y"], 425.0);
    std::fs::write(&board_manifest, before_attach).unwrap();
    let recovered = manager.post(&entries, board_tree).json();
    assert_eq!(recovered, attached);
    assert_eq!(manager.get(&attached_tree).json()["head"], created_inside["head"]);

    // Two worker jobs may wait while a placement commits to the same workspace. The
    // completed jobs must re-read it before allocating their default positions.
    let creating: Vec<_> = ["create-concurrent-a", "create-concurrent-b"].into_iter()
        .map(|key| {
            let entries = entries.clone();
            let port = manager.port;
            std::thread::spawn(move || post_json(port, &entries, &json!({
                "idempotency_key":key, "model":"krea2", "seed":103,
                "prompt":"fixture wait for release"
            })))
        }).collect();
    manager.wait_for("concurrent workspace reservations", |_| {
        let snapshot: Value = serde_json::from_slice(&std::fs::read(&board_manifest).unwrap()).unwrap();
        snapshot["pending"].as_array().is_some_and(|commands| commands.len() == 2)
    });
    let move_during_creation = manager.post(&format!("{entries}/{attached_id}/placement"),
        json!({"idempotency_key":"moved-while-creating","x":0,"y":500}));
    assert_eq!(move_during_creation.status, 200, "{}", move_during_creation.json());
    assert_eq!(move_during_creation.json()["trees"].as_array().unwrap().len(), 2);
    let conflicting = manager.post(&format!("{entries}/{attached_id}/placement"),
        json!({"idempotency_key":"create-concurrent-a","x":0,"y":600}));
    assert_eq!(conflicting.status, 409, "{}", conflicting.json());
    std::fs::write(setup.dir.join("experiments").join(".test-release"), "").unwrap();
    for creating in creating {
        let completed = creating.join().unwrap();
        assert_eq!(completed.status, 200, "{}", completed.json());
    }
    let workspace_before_restart = manager.get(&board).json();
    let placed: Vec<_> = workspace_before_restart["trees"].as_array().unwrap()
        .iter().map(|placement| placement["y"].as_f64().unwrap()).collect();
    assert_eq!(placed, [25.0, 500.0, 900.0, 1300.0]);

    let editable = manager.post(&format!("{tree}/edit"),
        json!({"expected_revision":initial["head"],"idempotency_key":"base","stack":"base"}));
    assert_eq!(editable.status, 200, "{}", editable.json());
    let editable = editable.json();
    assert_eq!(editable["revisions"][1]["settings"]["adapters"], json!([]));
    let named = manager.post(&format!("{tree}/edit"),
        json!({"expected_revision":editable["head"],"idempotency_key":"demo","stack":"demo"}));
    assert_eq!(named.status, 200, "{}", named.json());
    let named = named.json();
    let advance_body = json!({"expected_revision":named["head"],"idempotency_key":"advance-1"});
    let advance = format!("{tree}/advance");
    let worker = std::thread::spawn({
        let advance = advance.clone();
        let advance_body = advance_body.clone();
        let port = manager.port;
        move || post_json(port, &advance, &advance_body)
    });
    manager.wait_for("first advance lock", |m| m.get(&tree).json()["locked"] == true);
    let race = manager.post(&format!("{tree}/edit"),
        json!({"expected_revision":named["head"],"idempotency_key":"racing-edit","stack":"base"}));
    assert_eq!(race.status, 409, "{}", race.json());
    let advanced = worker.join().unwrap();
    assert_eq!(advanced.status, 200, "{}", advanced.json());
    let step = advanced.json();
    assert_eq!(step["revisions"][3]["step"], 1);
    let measured = &step["revisions"][3]["measurements"];
    assert!(measured["checkpoint_bytes"].as_u64().unwrap() > 0);
    assert!(measured["checkpoint_read_ms"].as_f64().unwrap() > 0.0);
    assert!(measured["artifact_save_ms"].as_f64().unwrap() > 0.0);
    assert!(measured["worker_round_trip_ms"].as_f64().unwrap() >= 75.0);
    assert_eq!(measured["worker_lane_ms"], 75.0);
    assert_eq!(measured["checkpoint_write_ms"], 1.0);
    let reference = manager.post(&format!("{tree}/reference"),
        json!({"expected_revision":named["head"]}));
    assert_eq!(reference.status, 200, "{}", reference.json());
    assert_eq!(reference.json()["tensor_digests"][0], step["revisions"][3]["tensor_digest"]);
    assert_eq!(step["revisions"][3]["settings"]["adapters"][0]["weight"], 1.0);
    assert_eq!(manager.post(&advance, advance_body.clone()).json()["head"], step["head"]);
    assert_eq!(manager.post(&advance, json!({"expected_revision":named["head"],
        "idempotency_key":"advance-1","prompt":"a conflicting replay"})).status, 409);

    let unavailable = manager.post(&advance, json!({"expected_revision":step["head"],
        "idempotency_key":"bad-artifact","prompt":"fixture bad artifact"}));
    assert_eq!(unavailable.status, 502);
    assert_eq!(unavailable.json()["error"]["revision"], step["head"]);
    let truncated = manager.post(&advance, json!({"expected_revision":step["head"],
        "idempotency_key":"truncated-preview","prompt":"fixture truncated preview"}));
    assert_eq!(truncated.status, 502);
    assert_eq!(manager.get(&tree).json()["head"], step["head"]);
    assert!(std::fs::read_dir(setup.dir.join("experiments")).unwrap()
        .all(|entry| !entry.unwrap().file_name().to_string_lossy().starts_with(".job-")));
    assert_eq!(manager.post("/v1/images/generations",
        json!({"model":"krea2","prompt":"ordinary image","fake_mcp_image":true})).status, 200);

    write_weight(2.0);
    manager.stop();
    // Phase 1 manifests have no explicit pin pointer. The first advance's parent
    // supplies the original pin when an older tree is opened.
    let tree_manifest = setup.dir.join("experiments").join(id).join("tree.json");
    let mut legacy: Value = serde_json::from_slice(&std::fs::read(&tree_manifest).unwrap()).unwrap();
    legacy.as_object_mut().unwrap().remove("pinned_revision");
    assert!(legacy["revisions"][0]["settings"].get("opening_steps").is_none());
    std::fs::write(&tree_manifest, serde_json::to_vec(&legacy).unwrap()).unwrap();
    let mut manager = setup.start();
    assert_eq!(manager.get(&tree).json()["head"], step["head"]);
    let thumbnail_response = manager.get(thumbnail);
    assert_eq!(thumbnail_response.status, 200);
    assert_eq!(thumbnail_response.headers["content-type"], "image/png");
    let legacy_artifacts = tree_manifest.parent().unwrap().join(initial["head"].as_str().unwrap());
    let cached_thumbnail = std::fs::read_dir(&legacy_artifacts).unwrap().map(|entry| entry.unwrap().path())
        .find(|path| path.file_name().unwrap().to_string_lossy().starts_with("thumbnail-")).unwrap();
    assert_eq!(std::fs::read(cached_thumbnail).unwrap(), thumbnail_response.body);
    let original_preview = legacy_artifacts.join("preview.png");
    let parked_preview = legacy_artifacts.join("parked-preview.png");
    std::fs::rename(&original_preview, &parked_preview).unwrap();
    assert_eq!(manager.get(thumbnail).body, thumbnail_response.body);
    std::fs::rename(parked_preview, original_preview).unwrap();
    assert_eq!(manager.post(&workspaces, workspace_request).json()["id"], workspace["id"]);
    assert_eq!(manager.get(&board).json()["trees"], workspace_before_restart["trees"]);
    assert_eq!(manager.post(API, create).json()["id"], initial["id"]);
    let resumed = manager.post(&advance,
        json!({"expected_revision":step["head"],"idempotency_key":"advance-2",
               "prompt":"red glass teapot","noise":{"seed":80,"strength":0.3,"grain":1}}));
    assert_eq!(resumed.status, 200, "{}", resumed.json());
    let resumed = resumed.json();
    assert_eq!(resumed["revisions"][4]["settings"]["adapters"][0]["weight"], 1.0);
    assert_eq!(resumed["revisions"][4]["settings"]["opening_steps"], 2);
    assert_eq!(resumed["revisions"][4]["noise"]["seed"], 80);
    let restart = format!("{tree}/restart");
    assert_eq!(manager.post(&restart, json!({"expected_revision":resumed["head"],
        "idempotency_key":"bad-restart","stack":"base"})).status, 409);
    let restarted = manager.post(&restart, json!({"expected_revision":resumed["head"],
        "idempotency_key":"restart","seed":101}));
    assert_eq!(restarted.status, 200, "{}", restarted.json());
    let restarted = restarted.json();
    assert_eq!(restarted["revisions"][5]["step"], 0);
    assert_eq!(restarted["revisions"][5]["parent"], resumed["head"]);
    assert_eq!(restarted["locked"], true);
    let copied = manager.post(API, json!({"from_tree":id,"idempotency_key":"copy"}));
    assert_eq!(copied.status, 200, "{}", copied.json());
    assert_eq!(copied.json()["locked"], false);
    assert_eq!(copied.json()["revisions"][0]["settings"]["adapters"][0]["weight"], 2.0);
    let copied = copied.json();
    let copied_path = format!("{API}/{}", copied["id"].as_str().unwrap());
    let fail_first = manager.post(&format!("{copied_path}/advance"),
        json!({"expected_revision":copied["head"],"idempotency_key":"failing-first",
               "prompt":"fixture bad artifact"}));
    assert_eq!(fail_first.status, 502);
    let frozen = manager.get(&copied_path).json();
    assert_eq!(frozen["locked"], true);
    assert_eq!(frozen["head"], copied["head"]);
    assert_eq!(manager.post(&format!("{copied_path}/edit"),
        json!({"expected_revision":copied["head"],"idempotency_key":"late-edit","stack":"base"})).status, 409);
    assert_eq!(manager.post(&format!("{copied_path}/advance"),
        json!({"expected_revision":copied["head"],"idempotency_key":"first-retry"})).status, 200);

    let preview = manager.post(&format!("{tree}/noise-preview"), json!({
        "expected_revision":restarted["head"], "noise":{"seed":80,"strength":0.3,"grain":1}
    }));
    assert_eq!(preview.status, 200, "{}", preview.json());
    assert_eq!(preview.json()["step"], 0);
    assert!(preview.json()["mask_b64"].is_string());

    let detached_body = json!({"expected_revision":restarted["head"],
                              "idempotency_key":"detached"}).to_string();
    let mut detached = TcpStream::connect(("127.0.0.1", manager.port)).unwrap();
    write!(detached,
        "POST {advance} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {KEY}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{detached_body}",
        detached_body.len()).unwrap();
    std::thread::sleep(Duration::from_millis(35));
    drop(detached);
    manager.wait_for("detached advance to commit", |m| m.get(&tree).json()["head"] != restarted["head"]);
    let final_tree = manager.get(&tree).json();
    let head = final_tree["head"].as_str().unwrap();
    let checkpoint = setup.dir.join("experiments").join(id).join(head).join("checkpoint.bin");
    std::fs::write(checkpoint, b"interrupted checkpoint").unwrap();
    let corrupt = manager.post(&advance, json!({"expected_revision":head,"idempotency_key":"corrupt"}));
    assert_eq!(corrupt.status, 500);
    assert_eq!(corrupt.json()["error"]["revision"], head);
    assert_eq!(manager.get(&tree).json()["head"], head);

    let fork = format!("{tree}/fork");
    let older = &step["revisions"][3];
    let fork_a_body = json!({"expected_revision":older["id"],"idempotency_key":"fork-a","prompt":"branch a"});
    let fork_prelock = manager.post(&fork,
        json!({"expected_revision":editable["head"],"idempotency_key":"old-stack"}));
    assert_eq!(fork_prelock.status, 409);
    let fork_a = manager.post(&fork, fork_a_body.clone());
    assert_eq!(fork_a.status, 200, "{}", fork_a.json());
    let fork_a = fork_a.json();
    let a = fork_a["revisions"].as_array().unwrap().last().unwrap();
    let fork_b = manager.post(&fork,
        json!({"expected_revision":older["id"],"idempotency_key":"fork-b","prompt":"branch b"}));
    assert_eq!(fork_b.status, 200, "{}", fork_b.json());
    let fork_b = fork_b.json();
    let b = fork_b["revisions"].as_array().unwrap().last().unwrap();
    assert_eq!(a["parent"], older["id"]);
    assert_eq!(b["parent"], older["id"]);
    let path = older["address"].as_str().unwrap().split_once('@').unwrap().0;
    assert_eq!(a["address"], format!("{path}/1a@2"));
    assert_eq!(b["address"], format!("{path}/1b@2"));
    assert_eq!(fork_b["revisions"][3]["child_count"], 3);
    let old_noise = manager.post(&format!("{tree}/noise-preview"), json!({
        "expected_revision":older["id"], "noise":{"seed":79,"strength":0.3,"grain":1}
    }));
    assert_eq!(old_noise.status, 200, "{}", old_noise.json());
    assert_eq!(old_noise.json()["step"], 1);
    assert_eq!(manager.post(&fork, fork_a_body).json()["command_revision"], a["id"]);
    let nested = manager.post(&fork, json!({"expected_revision":a["id"],"idempotency_key":"nested"}));
    assert_eq!(nested.status, 200, "{}", nested.json());
    assert_eq!(nested.json()["revisions"].as_array().unwrap().last().unwrap()["address"],
        format!("{path}/1a/2a@3"));
    let continued = manager.post(&format!("{tree}/continue"),
        json!({"expected_revision":b["id"],"idempotency_key":"continue-b"}));
    assert_eq!(continued.status, 200, "{}", continued.json());
    assert_eq!(continued.json()["revisions"].as_array().unwrap().last().unwrap()["address"],
        format!("{path}/1b@3"));
    assert_eq!(manager.post(&format!("{tree}/continue"),
        json!({"expected_revision":b["id"],"idempotency_key":"continue-b-again"})).status, 409);
    let mut after_schedule = continued.json();
    let final_revision = after_schedule["head"].clone();
    let noise = json!({"seed":80,"strength":0.3,"grain":1});
    let preview = manager.post(&format!("{tree}/noise-preview"),
        json!({"expected_revision":final_revision,"noise":noise}));
    assert_eq!(preview.status, 200, "{}", preview.json());
    assert_eq!(preview.json()["step"], 3);
    for step in 4..=5 {
        let next = manager.post(&format!("{tree}/continue"), json!({
            "expected_revision": after_schedule["head"],
            "idempotency_key": format!("refinement-{step}"),
            "noise":noise,
        }));
        assert_eq!(next.status, 200, "{}", next.json());
        after_schedule = next.json();
        let revision = after_schedule["revisions"].as_array().unwrap().last().unwrap();
        assert_eq!(revision["step"], step);
        assert_eq!(revision["total_steps"], 3);
        assert_eq!(revision["preview_kind"], "refined_image");
    }
    let refinement_fork = manager.post(&fork,
        json!({"expected_revision":final_revision,"idempotency_key":"refinement-fork"}));
    assert_eq!(refinement_fork.status, 200, "{}", refinement_fork.json());
    let refinement_fork = refinement_fork.json();
    let forked = refinement_fork["revisions"].as_array().unwrap().last().unwrap();
    assert_eq!(forked["parent"], final_revision);
    assert_eq!(forked["step"], 4);
    assert_eq!(forked["preview_kind"], "refined_image");
    let historical_restart = manager.post(&format!("{tree}/fork-restart"),
        json!({"expected_revision":a["id"],"idempotency_key":"restart-a","seed":103}));
    assert_eq!(historical_restart.status, 200, "{}", historical_restart.json());
    let historical_restart = historical_restart.json();
    let restarted_a = historical_restart["revisions"].as_array().unwrap().last().unwrap();
    assert_eq!(restarted_a["parent"], a["id"]);
    assert_eq!(restarted_a["address"], format!("{path}/1a/2b@0"));
    assert_eq!(restarted_a["settings"]["seed"], 103);
    // Plugin drift permits use of the saved checkpoint without replay.
    manager.stop();
    std::fs::write(setup.dir.join("home/architectures/krea2.so"), b"rebuilt plugin").unwrap();
    let mut manager = setup.start();
    let selected = after_schedule["head"].as_str().unwrap();
    let continuation = format!("{tree}/continue");
    let refine = json!({"expected_revision":selected, "idempotency_key":"refine-after-build",
                       "prompt":"refine the glaze","seed":203,"noise":noise});
    let workspace_before_build = manager.get(&board).json();
    let checkpoint_url = after_schedule["revisions"].as_array().unwrap().last().unwrap()
        ["artifacts"]["checkpoint"]["url"].as_str().unwrap();
    let original_checkpoint = manager.get(checkpoint_url);
    assert_eq!(original_checkpoint.status, 200);
    let checkpoint_path = tree_manifest.parent().unwrap().join(selected).join("checkpoint.bin");

    let request_count = |manager: &Mgr| {
        manager.get("/upstream/krea2/fake/state").json()["requests"].as_u64().unwrap()
    };
    let request = json!({"expected_revision":selected,"noise":noise});
    let preview = manager.post(&format!("{tree}/noise-preview"), request);
    assert_eq!(preview.status, 200, "{}", preview.json());
    assert_eq!(preview.json()["step"], 5);
    assert_eq!(preview.json()["warnings"], json!([]));
    assert_eq!(request_count(&manager), 1);

    let original_manifest: Value = serde_json::from_slice(&std::fs::read(&tree_manifest).unwrap()).unwrap();
    let original_revisions = original_manifest["revisions"].as_array().unwrap();
    let selected_index = original_revisions.iter().position(|revision| revision["id"] == selected).unwrap();
    let mut legacy = original_manifest.clone();
    let saved = legacy["revisions"][selected_index].as_object_mut().unwrap();
    saved.remove("tensor_digest");
    saved.remove("provenance");
    saved.remove("warnings");
    let legacy_manifest = serde_json::to_vec(&legacy).unwrap();
    std::fs::write(&tree_manifest, &legacy_manifest).unwrap();
    let before_resume = manager.get(&tree).json();

    std::fs::write(&checkpoint_path, b"interrupted checkpoint").unwrap();
    let corrupt = manager.post(&continuation, refine.clone());
    assert_eq!(corrupt.status, 500, "{}", corrupt.json());
    assert_eq!(corrupt.json()["error"]["revision"], selected);
    assert_eq!(request_count(&manager), 1);
    assert_eq!(std::fs::read(&tree_manifest).unwrap(), legacy_manifest);

    // Even with a matching storage digest, the worker must reject a malformed checkpoint.
    let mut malformed = legacy.clone();
    malformed["revisions"][selected_index]["checkpoint_digest"] = json!(binary_sha256(&checkpoint_path));
    let malformed_manifest = serde_json::to_vec(&malformed).unwrap();
    std::fs::write(&tree_manifest, &malformed_manifest).unwrap();
    let corrupt = manager.post(&continuation, refine.clone());
    assert_eq!(corrupt.status, 400, "{}", corrupt.json());
    assert_eq!(corrupt.json()["error"]["message"], "invalid test checkpoint");
    assert_eq!(request_count(&manager), 2);
    assert_eq!(std::fs::read(&tree_manifest).unwrap(), malformed_manifest);
    std::fs::write(&tree_manifest, &legacy_manifest).unwrap();
    std::fs::write(&checkpoint_path, &original_checkpoint.body).unwrap();

    let failed = manager.post(&continuation, json!({"expected_revision":selected,
        "idempotency_key":"refinement-bad-artifact","prompt":"fixture bad artifact"}));
    assert_eq!(failed.status, 502, "{}", failed.json());
    assert_eq!(std::fs::read(&tree_manifest).unwrap(), legacy_manifest);
    assert_eq!(manager.get(&board).json(), workspace_before_build);

    let before_count = request_count(&manager);
    let refined = manager.post(&continuation, refine.clone());
    assert_eq!(refined.status, 200, "{}", refined.json());
    let refined = refined.json();
    assert_eq!(refined["id"], id);
    assert_eq!(manager.get(&board).json(), workspace_before_build);
    let before_revisions = before_resume["revisions"].as_array().unwrap();
    let revisions = refined["revisions"].as_array().unwrap();
    assert_eq!(revisions.len(), before_revisions.len() + 1);
    for (before, after) in before_revisions.iter().zip(revisions) {
        let mut expected = before.clone();
        if before["id"] == selected {
            expected["child_count"] = json!(before["child_count"].as_u64().unwrap() + 1);
        }
        assert_eq!(after, &expected);
    }
    let mut refined_manifest: Value = serde_json::from_slice(&std::fs::read(&tree_manifest).unwrap()).unwrap();
    legacy["revisions"][selected_index]["tensor_digest"] = Value::Null;
    assert_eq!(refined_manifest["revisions"].as_array().unwrap()[..before_revisions.len()],
        legacy["revisions"].as_array().unwrap()[..]);
    assert_eq!(manager.get(checkpoint_url).body, original_checkpoint.body);
    let refined_step = revisions.last().unwrap();
    assert_eq!(refined_step["parent"], selected);
    assert_eq!(refined_step["address"], format!("{path}/1b@6"));
    assert_eq!(refined_step["preview_kind"], "refined_image");
    assert_eq!(refined_step["settings"]["prompt"], "refine the glaze");
    assert_eq!(refined_step["settings"]["seed"], 203);
    assert_eq!(refined_step["settings"]["adapters"][0]["weight"], 1.0);
    assert_eq!(refined_step["noise"], noise);
    assert_eq!(refined["command_revision"], refined_step["id"]);
    check_provenance(&manager, refined_step);
    assert_eq!(refined_step["warnings"], json!([]));
    let resume_count = request_count(&manager);
    assert_eq!(resume_count, before_count + 1);
    let retry = manager.post(&continuation, refine).json();
    assert_eq!(retry["command_revision"], refined_step["id"]);
    assert_eq!(retry["revisions"], refined["revisions"]);
    assert_eq!(request_count(&manager), resume_count);

    // Restore the fixture's original digest for the explicit rebuild checks below.
    refined_manifest["revisions"][selected_index] = original_revisions[selected_index].clone();
    std::fs::write(&tree_manifest, serde_json::to_vec(&refined_manifest).unwrap()).unwrap();

    let next = manager.post(&continuation, json!({"expected_revision":refined_step["id"],
        "idempotency_key":"continue-with-current-build"}));
    assert_eq!(next.status, 200, "{}", next.json());
    let next = next.json();
    let next_step = next["revisions"].as_array().unwrap().last().unwrap();
    assert_eq!(next_step["parent"], refined_step["id"]);
    assert_eq!(next_step["address"], format!("{path}/1b@7"));
    assert_eq!(next_step["warnings"], json!([]));
    assert_eq!(request_count(&manager), resume_count + 1);
    assert_eq!(manager.get(&board).json(), workspace_before_build);

    // Replacing only the executable also permits a continuation with the saved checkpoint.
    manager.stop();
    std::fs::OpenOptions::new().append(true).open(&worker_path).unwrap()
        .write_all(b"rebuilt worker").unwrap();
    let rebuilt_engine_sha256 = binary_sha256(&worker_path);
    assert_ne!(rebuilt_engine_sha256, engine_sha256);
    let manager = setup.start();
    let executable_resume = manager.post(&continuation, json!({"expected_revision":next_step["id"],
        "idempotency_key":"continue-after-executable"}));
    assert_eq!(executable_resume.status, 200, "{}", executable_resume.json());
    let next = executable_resume.json();
    let current = next["revisions"].as_array().unwrap().last().unwrap();
    assert_eq!(current["parent"], next_step["id"]);
    assert_eq!(current["address"], format!("{path}/1b@8"));
    assert_eq!(current["warnings"][0]["code"], "build_changed");
    assert_eq!(current["provenance"]["engine_sha256"], rebuilt_engine_sha256);
    assert_eq!(request_count(&manager), 1);
    assert_eq!(manager.get(&board).json(), workspace_before_build);

    // The explicit API still creates a separate tree when requested.
    let before_rebuild = std::fs::read(&tree_manifest).unwrap();
    let rebuild = json!({"from_tree":id,"from_revision":selected,"rebuild":true,
                        "idempotency_key":"rebuild-refinement","prompt":"refine the glaze",
                        "seed":203,"noise":noise});
    let result = manager.post(&entries, rebuild.clone());
    assert_eq!(result.status, 200, "{}", result.json());
    let result = result.json();
    let rebuilt_id = result["command_tree"].as_str().unwrap();
    assert_ne!(rebuilt_id, id);
    assert_eq!(manager.post(&entries, rebuild.clone()).json()["command_tree"], rebuilt_id);
    let rebuilt = manager.get(&format!("{API}/{rebuilt_id}")).json();
    assert_eq!(rebuilt["source"], json!({"tree":id,"revision":selected}));
    assert_eq!(rebuilt["locked"], true);
    let revisions = rebuilt["revisions"].as_array().unwrap();
    assert_eq!(revisions.len(), 7);
    assert_eq!(revisions[5]["tensor_digest"], after_schedule["revisions"].as_array().unwrap().last().unwrap()["tensor_digest"]);
    assert_eq!(revisions[6]["step"], 6);
    assert_eq!(revisions[6]["preview_kind"], "refined_image");
    assert_eq!(revisions[6]["settings"]["prompt"], "refine the glaze");
    assert_eq!(revisions[6]["settings"]["seed"], 203);
    assert_eq!(revisions[6]["settings"]["adapters"][0]["weight"], 1.0);
    assert_eq!(revisions[6]["noise"]["seed"], 80);
    assert_eq!(revisions[6]["provenance"]["engine_sha256"], rebuilt_engine_sha256);
    assert_eq!(std::fs::read(&tree_manifest).unwrap(), before_rebuild);

    let mut mismatched: Value = serde_json::from_slice(&before_rebuild).unwrap();
    let saved = mismatched["revisions"].as_array_mut().unwrap().iter_mut()
        .find(|revision| revision["id"] == selected).unwrap();
    saved["tensor_digest"] = json!("fnv1a64:ffffffffffffffff");
    std::fs::write(&tree_manifest, serde_json::to_vec(&mismatched).unwrap()).unwrap();
    let mut mismatch = rebuild;
    mismatch["idempotency_key"] = json!("rebuild-mismatch");
    let rejected = manager.post(&entries, mismatch);
    assert_eq!(rejected.status, 409, "{}", rejected.json());
    assert!(rejected.json()["error"]["message"].as_str().unwrap().contains("did not reproduce"));
    assert_eq!(manager.get(&board).json()["trees"], result["trees"]);
    assert!(std::fs::read_dir(&production).unwrap().all(|entry|
        !entry.unwrap().file_name().to_string_lossy().starts_with(".rebuild-")));
    std::fs::write(&tree_manifest, before_rebuild).unwrap();

    let before_restart_count = request_count(&manager);
    let restart_after_build = manager.post(&format!("{tree}/fork-restart"),
        json!({"expected_revision":selected,"idempotency_key":"restart-after-build","seed":204}));
    assert_eq!(restart_after_build.status, 200, "{}", restart_after_build.json());
    let next = restart_after_build.json();
    let restarted = next["revisions"].as_array().unwrap().last().unwrap();
    assert_eq!(restarted["parent"], selected);
    assert_eq!(restarted["step"], 0);
    assert_eq!(restarted["settings"]["seed"], 204);
    assert_eq!(restarted["warnings"][0]["code"], "build_changed");
    assert_eq!(request_count(&manager), before_restart_count + 1);

    // A new Lab schedule can be selected at step zero and is inherited by all
    // commands that continue the recipe.
    let opening_tree = manager.post(API, json!({
        "model":"krea2", "prompt":"ceramic teapot", "seed":100, "steps":3,
        "opening_steps":5, "idempotency_key":"five-opening-steps",
    }));
    assert_eq!(opening_tree.status, 200, "{}", opening_tree.json());
    let opening_tree = opening_tree.json();
    let opening_id = opening_tree["id"].as_str().unwrap();
    let opening_path = format!("{API}/{opening_id}");
    assert_eq!(opening_tree["revisions"][0]["total_steps"], 6);
    assert_eq!(opening_tree["revisions"][0]["settings"]["opening_steps"], 5);
    let advance_path = format!("{opening_path}/advance");
    let changed = manager.post(&advance_path, json!({
        "expected_revision":opening_tree["head"], "opening_steps":6,
        "idempotency_key":"cannot-change-opening-during-advance",
    }));
    assert_eq!(changed.status, 409, "{}", changed.json());
    let edited = manager.post(&format!("{opening_path}/edit"), json!({
        "expected_revision":opening_tree["head"], "opening_steps":6,
        "idempotency_key":"six-opening-steps",
    }));
    assert_eq!(edited.status, 200, "{}", edited.json());
    let edited = edited.json();
    assert_eq!(edited["revisions"][1]["total_steps"], 7);
    let opening_advance = manager.post(&advance_path, json!({
        "expected_revision":edited["head"], "idempotency_key":"opening-first-advance",
    }));
    assert_eq!(opening_advance.status, 200, "{}", opening_advance.json());
    let opening_advance = opening_advance.json();
    assert_eq!(opening_advance["revisions"][2]["settings"]["opening_steps"], 6);
    assert_eq!(opening_advance["revisions"][2]["total_steps"], 7);
    let reference = manager.post(&format!("{opening_path}/reference"),
        json!({"expected_revision":edited["head"]}));
    assert_eq!(reference.status, 200, "{}", reference.json());
    assert_eq!(reference.json()["steps"], 7);
    let restart_path = format!("{opening_path}/fork-restart");
    let wrong_history = manager.post(&restart_path, json!({
        "expected_revision":opening_tree["head"], "idempotency_key":"unmatched-history",
    }));
    assert_eq!(wrong_history.status, 409, "{}", wrong_history.json());
    let wrong_restart = manager.post(&restart_path, json!({
        "expected_revision":edited["head"], "opening_steps":5,
        "idempotency_key":"unmatched-restart",
    }));
    assert_eq!(wrong_restart.status, 409, "{}", wrong_restart.json());
    let opening_restart = manager.post(&restart_path, json!({
        "expected_revision":edited["head"], "idempotency_key":"same-opening-restart",
    }));
    assert_eq!(opening_restart.status, 200, "{}", opening_restart.json());
    assert_eq!(opening_restart.json()["revisions"][3]["total_steps"], 7);
    let opening_rebuild = manager.post(API, json!({
        "from_tree":opening_id, "from_revision":opening_advance["head"], "rebuild":true,
        "idempotency_key":"rebuild-six-opening-steps",
    }));
    assert_eq!(opening_rebuild.status, 200, "{}", opening_rebuild.json());
    assert_eq!(opening_rebuild.json()["revisions"][2]["settings"]["opening_steps"], 6);
    for (override_steps, total) in [(None, 7), (Some(5), 6), (Some(2), 3)] {
        let mut copy = json!({
            "from_tree":opening_id, "from_revision":opening_advance["head"],
            "idempotency_key":format!("copy-opening-steps-{total}"),
        });
        if let Some(steps) = override_steps {
            copy["opening_steps"] = json!(steps);
        }
        let result = manager.post(API, copy);
        assert_eq!(result.status, 200, "{}", result.json());
        assert_eq!(result.json()["revisions"][0]["total_steps"], total);
    }
    let invalid = manager.post(API, json!({
        "from_tree":opening_id, "opening_steps":4, "idempotency_key":"unsupported-opening",
    }));
    assert_eq!(invalid.status, 400, "{}", invalid.json());

    // Simulate relinking both installed binaries while their processes are resident.
    let resident_pid = manager.get("/upstream/krea2/fake/state").json()["pid"].clone();
    for (path, running_digest) in [(&worker_path, &rebuilt_engine_sha256), (&manager_path, &manager_sha256)] {
        let replacement = path.with_extension("new");
        std::fs::copy(path, &replacement).unwrap();
        std::fs::OpenOptions::new().append(true).open(&replacement).unwrap()
            .write_all(b"newly installed executable").unwrap();
        std::fs::rename(&replacement, path).unwrap();
        assert_ne!(&binary_sha256(path), running_digest);
    }
    std::fs::write(setup.dir.join("model.rad"), b"replacement weights").unwrap();
    let before_replacement = request_count(&manager);
    let new_tree = manager.post(API, json!({"model":"krea2", "stack":"base",
        "seed":42, "prompt":"ceramic teapot", "idempotency_key":"new-after-replacement"}));
    assert_eq!(new_tree.status, 200, "{}", new_tree.json());
    let continued = manager.post(&continuation,
        json!({"expected_revision":next["head"],"idempotency_key":"continue-resident-worker"}));
    assert_eq!(continued.status, 200, "{}", continued.json());
    assert_eq!(request_count(&manager), before_replacement + 2);
    assert_eq!(manager.get("/upstream/krea2/fake/state").json()["pid"], resident_pid);
    let resumed = continued.json();
    let resumed_step = resumed["revisions"].as_array().unwrap().last().unwrap();
    assert_eq!(resumed_step["parent"], next["head"]);
    assert_eq!(resumed_step["step"], 1);
    assert_eq!(resumed_step["warnings"], json!([]));
    assert_eq!(resumed_step["provenance"]["manager_sha256"], manager_sha256);
    assert_eq!(resumed_step["provenance"]["engine_sha256"], rebuilt_engine_sha256);
    assert_eq!(manager.get(older["artifacts"]["checkpoint"]["url"].as_str().unwrap()).status, 200);
    assert_eq!(manager.get(thumbnail).body, thumbnail_response.body);
}

#[test]
fn experiment_continues_after_engine_options_and_asset_changes() {
    const API: &str = "/v1/experiments";
    let setup = Setup::new("experiment-engine-options");
    std::fs::write(setup.dir.join("routes.toml"), "").unwrap();
    for path in ["home/architectures", "home/kernels", "home/quantizers", "adapters"] {
        std::fs::create_dir_all(setup.dir.join(path)).unwrap();
    }
    let adapter = setup.dir.join("adapters/test.safetensors");
    for path in ["home/architectures/krea2.so", "model.rad", "adapters/test.safetensors"] {
        std::fs::write(setup.dir.join(path), b"fake fixture").unwrap();
    }
    std::fs::write(setup.dir.join("lora.conf"),
        "[krea2]\nfixture = test.safetensors\n[krea2:demo]\nfixture = 1.0\n").unwrap();
    let configure = |decode, model| setup.write_conf(&format!(
        "[model:krea2]\nuse = image\nmodel = {model}\nlora-profile = demo\nlora-dir = adapters\nlora-conf = lora.conf\nimage-decode = {decode}\n"),
        "radiance-home = home\nexperiment-store = experiments\n");
    let worker_requests = |manager: &Mgr| {
        manager.get("/upstream/krea2/fake/state").json()["requests"].as_u64().unwrap()
    };

    configure("remote", "model.rad");
    let mut manager = setup.start();
    let created = manager.post(API, json!({"model":"krea2","stack":"demo","seed":53,
        "prompt":"ceramic teapot","idempotency_key":"create"}));
    assert_eq!(created.status, 200, "{}", created.json());
    let created = created.json();
    let id = created["id"].as_str().unwrap();
    let tree = format!("{API}/{id}");
    let advance = manager.post(&format!("{tree}/advance"),
        json!({"expected_revision":created["head"],"idempotency_key":"first-advance"}));
    assert_eq!(advance.status, 200, "{}", advance.json());
    let before = advance.json();
    assert_eq!(before["locked"], true);
    let saved_step = before["revisions"].as_array().unwrap().last().unwrap();
    let checkpoint_url = saved_step["artifacts"]["checkpoint"]["url"].as_str().unwrap();
    let checkpoint = manager.get(checkpoint_url);
    assert_eq!(checkpoint.status, 200);

    manager.stop();
    let manifest_path = setup.dir.join("experiments").join(id).join("tree.json");
    let mut manifest: Value = serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
    let revision = manifest["revisions"].as_array_mut().unwrap().last_mut().unwrap();
    let recipe = &mut revision["settings"];
    recipe["assets"] = json!({
        "adapters": [{"name":"fixture", "weight":1.0, "file":{"path":"/obsolete-adapter"}}],
        "files": [{"path":"/obsolete-model"}],
        "configuration": {"model":"obsolete-model"},
        "build": ["obsolete-build"],
    });
    recipe["checkpoint_asset_identity"] = json!("obsolete identity");
    recipe["checkpoint_adapters"] = json!([{"name":"fixture","weight":1.0}]);
    std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    std::fs::remove_file(setup.dir.join("model.rad")).unwrap();
    std::fs::write(setup.dir.join("model-vae.rad"), b"fixture with decoder").unwrap();
    std::fs::write(&adapter, b"replacement adapter").unwrap();
    configure("local", "model-vae.rad");
    let manager = setup.start();
    assert!(manager.running().is_empty());
    let continuation = format!("{tree}/continue");
    let resume = json!({"expected_revision":saved_step["id"],"idempotency_key":"options-resume"});
    let continued = manager.post(&continuation, resume.clone());
    assert_eq!(continued.status, 200, "{}", continued.json());
    let continued = continued.json();
    assert_eq!(continued["id"], id);
    let resumed = continued["revisions"].as_array().unwrap().last().unwrap();
    assert_eq!(resumed["parent"], saved_step["id"]);
    assert_eq!(resumed["step"], saved_step["step"].as_u64().unwrap() + 1);
    assert_eq!(resumed["settings"], saved_step["settings"]);
    assert_eq!(resumed["warnings"], json!([]));
    let resumed_checkpoint = manager.get(resumed["artifacts"]["checkpoint"]["url"].as_str().unwrap());
    assert_eq!(resumed_checkpoint.status, 200);
    assert_eq!(resumed_checkpoint.json()["settings"]["loras"],
        json!([{"name":"fixture","weight":1.0}]));
    assert_eq!(worker_requests(&manager), 1);

    let replayed = manager.post(&continuation, resume.clone());
    assert_eq!(replayed.status, 200, "{}", replayed.json());
    assert_eq!(replayed.json()["command_revision"], resumed["id"]);
    assert_eq!(replayed.json()["revisions"], continued["revisions"]);
    assert_eq!(worker_requests(&manager), 1);
    assert_eq!(manager.get(checkpoint_url).body, checkpoint.body);

    let next = manager.post(&continuation,
        json!({"expected_revision":resumed["id"],"idempotency_key":"after-options-resume"}));
    assert_eq!(next.status, 200, "{}", next.json());
    let next = next.json();
    let next_step = next["revisions"].as_array().unwrap().last().unwrap();
    assert_eq!(next_step["parent"], resumed["id"]);
    assert_eq!(next_step["step"], resumed["step"].as_u64().unwrap() + 1);
    assert_eq!(next_step["warnings"], json!([]));
    assert_eq!(worker_requests(&manager), 2);

    std::fs::remove_file(&adapter).unwrap();
    configure("remote", "unavailable-file.rad");

    let preview = manager.post(&format!("{tree}/noise-preview"),
        json!({"expected_revision":next_step["id"],"noise":{"seed":53,"strength":0.5,"grain":1}}));
    assert_eq!(preview.status, 200, "{}", preview.json());
    assert_eq!(preview.json()["step"], next_step["step"]);
    assert_eq!(worker_requests(&manager), 3);

    let reference = manager.post(&format!("{tree}/reference"), json!({"expected_revision":next_step["id"]}));
    assert_eq!(reference.status, 200, "{}", reference.json());
    assert_eq!(reference.json()["steps"], next_step["total_steps"]);
    assert_eq!(worker_requests(&manager), 4);

    let continued = manager.post(&continuation,
        json!({"expected_revision":next_step["id"],"idempotency_key":"continue-resident",
               "prompt":"fixture no tensor digest"}));
    assert_eq!(continued.status, 200, "{}", continued.json());
    assert_eq!(worker_requests(&manager), 5);
    let continued = continued.json();
    let latest = continued["revisions"].as_array().unwrap().last().unwrap();
    assert_eq!(latest["parent"], next_step["id"]);
    assert_eq!(latest["step"], next_step["step"].as_u64().unwrap() + 1);
    assert_eq!(latest["settings"]["adapters"], next_step["settings"]["adapters"]);
    assert_eq!(latest["settings"]["prompt"], "fixture no tensor digest");
    assert!(latest["tensor_digest"].is_null());

    let replayed = manager.post(&continuation, resume);
    assert_eq!(replayed.status, 200, "{}", replayed.json());
    assert_eq!(replayed.json()["command_revision"], resumed["id"]);
    assert_eq!(worker_requests(&manager), 5);
}

#[test]
fn detail_stack_freezes_inputs_and_commits_cached_previews() {
    const API: &str = "/v1/experiments";
    let setup = Setup::new("experiment-detail");
    std::fs::write(setup.dir.join("routes.toml"), "").unwrap();
    for path in ["home/architectures", "home/kernels", "home/quantizers", "adapters"] {
        std::fs::create_dir_all(setup.dir.join(path)).unwrap();
    }
    for path in ["home/architectures/krea2.so", "model.rad"] {
        std::fs::write(setup.dir.join(path), b"fake fixture").unwrap();
    }
    std::fs::write(setup.dir.join("lora.conf"), "[krea2]\n").unwrap();
    setup.write_conf(
        "[model:krea2]\nuse = image\nmodel = model.rad\nlora-dir = adapters\nlora-conf = lora.conf\n",
        "radiance-home = home\nexperiment-store = experiments\n",
    );
    let mut manager = setup.start();
    let root = manager.post(API, json!({
        "model":"krea2","prompt":"ceramic teapot","seed":10,"steps":3,"idempotency_key":"new",
    }));
    assert_eq!(root.status, 200, "{}", root.json());
    let mut tree = root.json();
    let route = format!("{API}/{}", tree["id"].as_str().unwrap());
    let detail_route = |tree: &Value| format!("{route}/detail/{}", tree["head"].as_str().unwrap());
    assert_eq!(manager.get(&detail_route(&tree)).status, 409);
    for step in 1..=3 {
        let advance = manager.post(&format!("{route}/advance"), json!({
            "expected_revision":tree["head"], "idempotency_key":format!("pass-{step}")
        }));
        assert_eq!(advance.status, 200, "{}", advance.json());
        tree = advance.json();
    }
    let detail = detail_route(&tree);
    let post = |action: &str, body: Value| manager.post(&format!("{detail}/{action}"), body);
    let good = |action: &str, body: Value| {
        let response = post(action, body);
        assert_eq!(response.status, 200, "{}", response.json());
        response.json()
    };
    let selection = json!({"x":0,"y":0,"width":1,"height":1});
    let snapshot = manager.get(&detail).json();
    assert_eq!(snapshot["version"], 0);
    assert_eq!(snapshot["layers"], json!([]));
    assert_eq!(request(manager.port, "GET", &detail, &[], b"").status, 401);
    let baseline = manager.get(snapshot["baseline"].as_str().unwrap()).body;
    let preview = |version, step| good("preview", json!({
        "expected_version":version,"selection":selection,"step":step
    }))["preview"].clone();
    let zero = preview(0, 0);
    assert_eq!(manager.get(zero["canvas"].as_str().unwrap()).body, baseline);
    assert!(zero["patch"].is_null());
    assert!(zero["provenance"].is_null());
    assert_eq!(post("apply", json!({
        "expected_version":0,"preview_id":zero["id"],"idempotency_key":"zero",
    })).status, 400);
    assert_eq!(post("preview", json!({
        "expected_version":0,"selection":selection,"step":13
    })).status, 400);

    let first = preview(0, 1);
    assert_eq!(first["denoiser_evaluations"], 1);
    assert_eq!(first["seed"], 97);
    let provenance = &first["provenance"];
    assert!(provenance["generated_at"].as_str().unwrap().ends_with('Z'));
    assert_eq!(provenance["manager_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(provenance["engine_sha256"].as_str().unwrap().len(), 64);
    let patch = manager.get(first["patch"].as_str().unwrap()).body;
    let png = png::Decoder::new(std::io::Cursor::new(patch)).read_info().unwrap();
    for key in ["generated_at", "manager_sha256", "engine_sha256"] {
        assert!(png.info().uncompressed_latin1_text.iter().any(|chunk| {
            chunk.keyword == format!("radiance.{key}") && chunk.text == provenance[key].as_str().unwrap()
        }));
    }
    assert_eq!(preview(0, 3)["denoiser_evaluations"], 2);
    let cached = preview(0, 1);
    assert_eq!(cached["id"], first["id"]);
    assert_eq!(cached["denoiser_evaluations"], 0);
    let preview_png = manager.get(first["canvas"].as_str().unwrap()).body;
    let apply_first = json!({
        "expected_version":0,"preview_id":first["id"],"idempotency_key":"apply-first"
    });
    let applied = good("apply", apply_first.clone());
    assert_eq!(applied["version"], 1);
    assert_eq!(applied["layers"][0]["seed"], first["seed"]);
    assert_eq!(applied["layers"][0]["provenance"], first["provenance"]);
    assert_eq!(good("apply", apply_first.clone())["version"], 1);
    assert_eq!(
        post("apply", json!({"expected_version":1,"preview_id":first["id"],"idempotency_key":"apply-first"})).status,
        409
    );
    assert_eq!(manager.get(applied["canvas"].as_str().unwrap()).body, preview_png);
    let thumbnail_url = applied["thumbnail"].as_str().unwrap();
    let thumbnail = manager.get(thumbnail_url);
    assert_eq!(thumbnail.status, 200);
    let thumbnail_header = png::Decoder::new(std::io::Cursor::new(&thumbnail.body)).read_info().unwrap();
    assert!(thumbnail_header.info().width.max(thumbnail_header.info().height) <= 192);
    assert_eq!(manager.get(thumbnail_url).body, thumbnail.body);
    assert_eq!(post("export", json!({"expected_version":1})).body, preview_png);
    assert_eq!(post("export", json!({"expected_version":0})).status, 409);

    let a = &applied["layers"][0]["id"];
    let second = preview(1, 2);
    let applied = good("apply", json!({
        "expected_version":1,"preview_id":second["id"],"idempotency_key":"apply-second"
    }));
    let b = &applied["layers"][1]["id"];
    let hidden = good("toggle", json!({
        "expected_version":2,"layer_id":a,"visible":false,"idempotency_key":"hide-a"
    }));
    assert_eq!(hidden["layers"][0]["visible"], false);
    assert_eq!(hidden["layers"][1]["stale"], true);
    let edit = good("preview", json!({
        "expected_version":3,"layer_id":b,"step":3
    }));
    assert_eq!(edit["preview"]["denoiser_evaluations"], 1);
    assert_eq!(edit["preview"]["context"], second["context"]);
    assert_eq!(manager.get(edit["preview"]["context"].as_str().unwrap()).body, preview_png);

    let rebased = good("rebase", json!({
        "expected_version":3,"layer_id":b,"idempotency_key":"rebase"
    }));
    assert_eq!(rebased["layers"][1]["stale"], false);
    assert_eq!(rebased["layers"][1]["step"], 2);
    let renamed = good("rename", json!({
        "expected_version":4,"layer_id":b,"name":"Glaze","idempotency_key":"rename"
    }));
    assert_eq!(renamed["layers"][1]["name"], "Glaze");
    assert_eq!(renamed["canvas"], rebased["canvas"]);
    let reordered = good("reorder", json!({
        "expected_version":5,"layer_ids":[b,a],"idempotency_key":"reorder"
    }));
    assert_eq!(reordered["layers"][0]["id"], *b);
    let deleted = good("delete", json!({
        "expected_version":6,"layer_id":a,"idempotency_key":"delete"
    }));
    assert_eq!(deleted["layers"].as_array().unwrap().len(), 1);
    assert_eq!(manager.get(&route).json()["revisions"][3]["detail"]["layer_count"], 1);
    manager.stop();
    let manager = setup.start();
    assert_eq!(manager.get(&detail).json()["layers"], deleted["layers"]);
    assert_eq!(manager.get(deleted["canvas"].as_str().unwrap()).status, 200);
}
