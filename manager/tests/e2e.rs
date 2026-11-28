//! The manager end to end with fake workers (src/bin/fake_worker.rs): no GPU. Each test runs its
//! own radiance-manager on loopback ports with its own radiance.conf.

use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const KEY: &str = "test-key-123";

/// The ports the tests may use: above the production manager's worker ports (worker-port-base
/// 18600 and the 256 above it) and below the kernel's ephemeral range (32768-60999), so no
/// outgoing connection holds them and no test ever listens where a production worker is about to.
///
/// They used to start at 12000 and wrap over 20000 ports, which covers 18600-18855: a test's
/// manager or fake worker could take the port radiance manager had just probed free for a real
/// worker. That is what "cannot bind 127.0.0.1:18608" of 11-16 01:55:04 was: six `cargo test`
/// runs stood at 01:54:54-01:55:24 while Swift restarted every 2.5 s.
const PORT_LO: u16 = 20000;
const PORT_SPAN: u16 = 12000;

/// The n-th block of 16 ports of the test process `pid` (its manager's listen port, then its
/// workers'): a pure function, so the range can be held to its bounds for every pid.
fn port_block_at(pid: u32, n: u16) -> u16 {
    let base = (pid % 375) as u16 * 32;
    PORT_LO + (base + n.wrapping_mul(16)) % PORT_SPAN
}

/// A block of 16 ports of its own for each manager a test starts, so parallel tests never take
/// each other's: ephemeral ports would overlap.
fn port_block() -> u16 {
    use std::sync::atomic::{AtomicU16, Ordering};
    static NEXT: AtomicU16 = AtomicU16::new(0);
    loop {
        let p = port_block_at(std::process::id(), NEXT.fetch_add(1, Ordering::SeqCst));
        if std::net::TcpListener::bind(("127.0.0.1", p)).is_ok() {
            return p;
        }
    }
}

/// No test port, for any test process and any block, is a port the production manager serves or
/// gives a worker (8000; 18600-18855), nor an ephemeral one.
#[test]
fn test_ports_never_overlap_the_production_managers() {
    let mut bad = Vec::new();
    for pid in 0..2000u32 {
        for n in 0..1024u16 {
            let p = port_block_at(pid, n);
            for q in [p, p + 15] {
                if (18600..18856).contains(&q) || q == 8000 || q >= 32768 || q < 1024 {
                    bad.push((pid, n, q));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{} test ports on production or ephemeral ports, e.g. {:?}", bad.len(), &bad[..bad.len().min(5)]);
}

/// A copy of an executable that can be run at once. Made by `cp` in a process of its own: a
/// copy written by this process holds a write descriptor that another test thread's fork inherits
/// for a moment, and an exec of the file meanwhile fails with ETXTBSY (a worker start that failed
/// about once in eight parallel runs).
fn copy_exe(from: &str, to: &std::path::Path) {
    let st = Command::new("cp").arg(from).arg(to).status().unwrap();
    assert!(st.success(), "cp {from} {}", to.display());
}

struct Mgr {
    child: Option<Child>,
    port: u16,
    dir: PathBuf,
    log: PathBuf,
}

struct Resp {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

impl Resp {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|_| panic!("not JSON: {}", String::from_utf8_lossy(&self.body)))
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

impl Mgr {
    fn start(models: &str, manager_extra: &str) -> Mgr {
        Self::start_env(models, manager_extra, &[])
    }
    fn start_env(models: &str, manager_extra: &str, env: &[(&str, &str)]) -> Mgr {
        let port = port_block();
        let base = port + 1;
        let dir = std::env::temp_dir().join(format!("rm-e2e-{}-{}", std::process::id(), port));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("keys"), format!("{KEY}\n")).unwrap();
        std::fs::write(dir.join("routes.toml"), ROUTES).unwrap();
        std::fs::write(dir.join("mcp.toml"), MCP_ROUTES).unwrap();
        let conf = format!(
            "[global]\nmem-kv-save-dir = {kv}\n\n{models}\n[manager]\nlisten = 127.0.0.1:{port}\nworker-binary = {fake}\n\
             worker-port-base = {base}\napi-keys-file = keys\nworker-health-poll-ms = 50\nworker-stop-timeout-s = 5\n\
             hot-cache-pool-chunk-mib = 1\nhot-cache-pool-initial-mib = 8\nhot-cache-pool-grow-watermark-mib = 2\n\
             hot-cache-pool-grow-step-mib = 4\nhot-cache-pool-max-mib = 32\nhot-cache-pool-shrink-below-mib = 0\n\
             hot-cache-pool-check-ms = 50\nhot-cache-pool-grow-room-mib = 0\nhot-cache-pool-regrow-hold-s = 0\n{manager_extra}\n",
            kv = dir.join("kv").display(),
            fake = env!("CARGO_BIN_EXE_radiance-fake-worker"),
        );
        std::fs::write(dir.join("radiance.conf"), conf).unwrap();
        let log = dir.join("manager.log");
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_radiance-manager"));
        cmd.arg("--config").arg(dir.join("radiance.conf"));
        for (k, v) in env {
            cmd.env(k, v);
        }
        let child = cmd
            .stdout(Stdio::from(std::fs::File::create(&log).unwrap()))
            .stderr(Stdio::from(std::fs::File::create(dir.join("manager.err")).unwrap()))
            .spawn()
            .unwrap();
        let m = Mgr { child: Some(child), port, dir, log };
        // Ready when it says so: a connect could reach another process's port.
        let t0 = Instant::now();
        while !std::fs::read_to_string(&m.log).unwrap_or_default().contains("listening on") {
            assert!(t0.elapsed() < Duration::from_secs(10), "the manager did not listen: {}", m.logs());
            std::thread::sleep(Duration::from_millis(20));
        }
        m
    }

    fn logs(&self) -> String {
        format!("(dir {} exists {}; manager alive {:?})\n", self.dir.display(), self.dir.exists(),
                self.child.as_ref().map(|c| unsafe { libc::kill(c.id() as i32, 0) } == 0))
            + &std::fs::read_to_string(&self.log).unwrap_or_default()
            + &std::fs::read_to_string(self.dir.join("manager.err")).unwrap_or_default()
    }

    fn raw(&self, method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
        let mut s = TcpStream::connect(("127.0.0.1", self.port))
            .unwrap_or_else(|e| panic!("connect {path}: {e}\n{}", self.logs()));
        let mut req = format!("{method} {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: {}\r\n", body.len());
        for (k, v) in headers {
            req += &format!("{k}: {v}\r\n");
        }
        req += "\r\n";
        s.write_all(req.as_bytes()).unwrap();
        s.write_all(body).unwrap();
        let mut out = Vec::new();
        s.read_to_end(&mut out).unwrap_or_else(|e| panic!("{method} {path}: {e}\n{}", self.logs()));
        out
    }

    fn req(&self, method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) -> Resp {
        let out = self.raw(method, path, headers, body);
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

    fn post(&self, path: &str, v: Value) -> Resp {
        self.req("POST", path, &[("Authorization", &format!("Bearer {KEY}")), ("Content-Type", "application/json")],
                 v.to_string().as_bytes())
    }
    fn get(&self, path: &str) -> Resp {
        self.req("GET", path, &[("Authorization", &format!("Bearer {KEY}"))], b"")
    }
    fn control(&self, path: &str) -> Resp {
        self.req("POST", path, &[], b"")
    }
    fn status(&self, model: &str) -> Value {
        let s = self.get("/manager/status").json();
        s["workers"].as_array().unwrap().iter().find(|w| w["model"] == model).cloned().unwrap()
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
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

const BASIC: &str = "[model:m1]\nmax-queued-requests = 4\nmax-waiting-requests = 2\n\
                     [model:krea2]\n[model:qwen-image]\n[manager:qwen-image]\ncapabilities-in = text,image\ncapabilities-out = image\n";
/// BASIC's routes file (`routes = routes.toml`): parameter sets and an alias.
const ROUTES: &str = "[krea2-skye]\nmodel = \"krea2\"\ndefaults = { lora_profile = \"skye\" }\n\
                      [krea2-edit]\nmodel = \"krea2\"\nset = { mode = \"identity_edit\" }\n\
                      [krea2-dual]\nmodel = \"krea2\"\nset = { sampler = \"euler_dpmpp_2m\" }\n\
                      [m1-fixed]\nmodel = \"m1\"\nset = { temperature = 0.7, chat_template_kwargs = { enable_thinking = false } }\n\
                      [qwen-edit]\nmodel = \"qwen-image\"\n";

#[test]
fn auth_models_aliases_presets_and_health() {
    let m = Mgr::start(BASIC, "routes = routes.toml\n");
    let h = m.req("GET", "/health", &[], b"");
    assert_eq!((h.status, h.body.as_slice()), (200, b"OK".as_slice()));
    assert_eq!(m.req("GET", "/v1/models", &[], b"").status, 401);
    assert_eq!(m.req("GET", "/v1/models", &[("Authorization", "Bearer nope")], b"").status, 401);
    assert_eq!(m.req("GET", "/v1/models", &[("x-api-key", KEY)], b"").status, 200);
    let list = m.get("/v1/models").json();
    let cards = list["data"].as_array().unwrap();
    let ids: Vec<String> = cards.iter()
        .map(|c| c["id"].as_str().unwrap().to_string()).collect();
    for want in ["m1", "krea2", "krea2-skye", "m1-fixed", "qwen-image", "qwen-edit"] {
        assert!(ids.contains(&want.to_string()), "{want} not in {ids:?}");
    }
    let card = m.get("/v1/models/qwen-edit").json();
    assert_eq!(card["parent"], "qwen-image");
    assert_eq!(card["capabilities"]["in"], json!(["text", "image"]));
    assert_eq!(card["capabilities"]["out"], json!(["image"]));
    let architecture = json!({ "input_modalities": ["text", "image"], "output_modalities": ["image"] });
    assert_eq!(card["architecture"], architecture);
    assert_eq!(cards.iter().find(|c| c["id"] == "qwen-image").unwrap()["architecture"], architecture);
    assert_eq!(m.get("/v1/models/nope").status, 404);
    // /v1/models never starts a worker.
    assert_eq!(m.status("m1")["state"], "stopped");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "nope"})).status, 404);
    assert_eq!(m.post("/v1/chat/completions", json!({"prompt": "x"})).status, 400);
}

#[test]
fn model_info_advertises_vision_and_dedicated_image_generation() {
    let config = format!("{BASIC}\n[manager:m1]\ncapabilities-in = text,image\ncapabilities-out = text\nsupports-function-calling = on\n\
        [manager:krea2]\ncapabilities-in = text,image\ncapabilities-out = image\n\
        [model:hidden]\n[manager:hidden]\nlisted = off\n");
    let m = Mgr::start(&config, "routes = routes.toml\n");
    assert_eq!(m.req("GET", "/v1/model/info", &[], b"").status, 401);
    let list = m.get("/v1/model/info").json();
    assert_eq!(list, m.get("/model/info").json());
    let entries = list["data"].as_array().unwrap();
    let info = |name| {
        &entries.iter().find(|entry| entry["model_name"] == name).unwrap()["model_info"]
    };
    assert_eq!(info("m1-fixed"), &json!({
        "mode": "chat", "supports_vision": true, "supported_output_modalities": ["text"], "supports_function_calling": true,
    }));
    for name in ["krea2", "krea2-skye", "qwen-image", "qwen-edit"] {
        assert_eq!(info(name), &json!({
            "mode": "image_generation", "supports_vision": true, "supported_output_modalities": ["image"],
        }));
    }
    assert_eq!(info("krea2-dual"), &json!({
        "mode": "image_generation", "supports_vision": false, "supported_output_modalities": ["image"],
    }));
    assert_eq!(info("krea2-edit"), &json!({
        "mode": "image_generation", "supports_vision": true, "supported_output_modalities": ["image"],
        "supported_endpoints": ["/v1/images/edits"],
    }));
    assert!(!entries.iter().any(|entry| entry["model_name"] == "hidden"));
    assert_eq!(m.get("/running").json(), json!({ "running": [] }));
}

#[test]
fn presets_and_aliases_rewrite_the_body_and_reach_the_shared_worker() {
    let m = Mgr::start(BASIC, "routes = routes.toml\n");
    let r = m.post("/v1/chat/completions", json!({"model": "m1-fixed", "temperature": 1.5, "chat_template_kwargs": {"x": 1}, "seed": 3}));
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    let got = &r.json()["received"];
    assert_eq!(got["model"], "m1");
    assert_eq!(got["temperature"], 0.7);
    assert_eq!(got["chat_template_kwargs"], json!({"enable_thinking": false}));
    assert_eq!(got["seed"], 3);
    assert_eq!(r.headers["x-radiance-worker"], "m1");
    assert_eq!(r.json()["xff"], "127.0.0.1");
    let r = m.post("/v1/images/generations", json!({"model": "krea2-skye", "prompt": "p"}));
    assert_eq!(r.json()["received"]["lora_profile"], "skye");
    assert_eq!(r.json()["received"]["model"], "krea2");
    let r = m.post("/v1/images/generations", json!({"model": "krea2-skye", "lora_profile": "edit"}));
    assert_eq!(r.json()["received"]["lora_profile"], "edit");
    // The alias and its worker are one process.
    let a = m.post("/v1/images/generations", json!({"model": "qwen-edit"}));
    assert_eq!(a.json()["received"]["model"], "qwen-image");
    assert_eq!(m.status("qwen-image")["starts"], 1);
    m.post("/v1/images/generations", json!({"model": "qwen-image"}));
    assert_eq!(m.status("qwen-image")["starts"], 1);
}

#[test]
fn multipart_edit_passes_the_image_through_byte_for_byte_with_the_model_rewritten() {
    let m = Mgr::start(BASIC, "routes = routes.toml\n");
    let bnd = "----radtest7MA4YWxk";
    let img: Vec<u8> = (0..3_000_000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    let mut body = Vec::new();
    body.extend_from_slice(format!("--{bnd}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nqwen-edit\r\n").as_bytes());
    body.extend_from_slice(format!("--{bnd}\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"a.png\"\r\nContent-Type: image/png\r\n\r\n").as_bytes());
    body.extend_from_slice(&img);
    body.extend_from_slice(format!("\r\n--{bnd}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nred\r\n--{bnd}--\r\n").as_bytes());
    let ct = format!("multipart/form-data; boundary={bnd}");
    let r = m.req("POST", "/v1/images/edits", &[("Authorization", &format!("Bearer {KEY}")), ("Content-Type", &ct)], &body);
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    let v = r.json();
    assert_eq!(v["fields"]["model"], "qwen-image");
    assert_eq!(v["fields"]["prompt"], "red");
    assert_eq!(v["files"][0]["bytes"], img.len());
    assert_eq!(v["files"][0]["sum"], radiance_manager::kvsave::sum(&img).to_string());
    // A preset on a form: scalar params become fields.
    let mut b3 = Vec::new();
    b3.extend_from_slice(format!("--{bnd}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nkrea2-skye\r\n--{bnd}--\r\n").as_bytes());
    let r = m.req("POST", "/v1/images/edits", &[("Authorization", &format!("Bearer {KEY}")), ("Content-Type", &ct)], &b3);
    assert_eq!(r.json()["fields"]["lora_profile"], "skye");
    assert_eq!(r.json()["fields"]["model"], "krea2");
    // Over max-body-mib: 413.
    let m2 = Mgr::start(BASIC, "max-body-mib = 1\n");
    let r = m2.req("POST", "/v1/images/edits", &[("Authorization", &format!("Bearer {KEY}")), ("Content-Type", &ct)], &body);
    assert_eq!(r.status, 413);
}

#[test]
fn sse_streams_through_and_a_client_disconnect_cancels_the_worker() {
    let m = Mgr::start(BASIC, "");
    let r = m.post("/v1/chat/completions", json!({"model": "m1", "stream": true, "fake_chunks": 4}));
    assert_eq!(r.status, 200);
    assert_eq!(r.headers["content-type"], "text/event-stream");
    let text = String::from_utf8_lossy(&r.body);
    assert_eq!(text.matches("data: ").count(), 5);
    assert!(text.ends_with("data: [DONE]\n\n"));

    // Chunks arrive as they are made, not at the end.
    let mut s = TcpStream::connect(("127.0.0.1", m.port)).unwrap();
    let body = json!({"model": "m1", "stream": true, "fake_chunks": 1000, "fake_delay_ms": 100}).to_string();
    write!(s, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {KEY}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    let mut rd = BufReader::new(s.try_clone().unwrap());
    let t0 = Instant::now();
    let mut line = String::new();
    loop {
        line.clear();
        rd.read_line(&mut line).unwrap();
        if line.starts_with("data: ") {
            break;
        }
    }
    assert!(t0.elapsed() < Duration::from_secs(2));
    drop(rd);
    s.shutdown(std::net::Shutdown::Both).unwrap();
    drop(s);
    m.wait_for("the worker to see the stream cancelled", |m| {
        m.get("/upstream/m1/fake/state").json()["cancelled"] == 1
    });
    // The lease went with it.
    m.wait_for("in_flight 0", |m| m.status("m1")["in_flight"] == 0);

    // A non-streaming request whose client leaves before the reply.
    let mut s = TcpStream::connect(("127.0.0.1", m.port)).unwrap();
    let body = json!({"model": "m1", "fake_delay_ms": 10000}).to_string();
    write!(s, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {KEY}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    m.wait_for("the request to reach the worker", |m| m.get("/upstream/m1/fake/state").json()["in_flight"] == 1);
    drop(s);
    m.wait_for("the worker to see the request cancelled", |m| {
        m.get("/upstream/m1/fake/state").json()["cancelled"] == 2
    });
}

#[test]
fn requests_hold_while_a_worker_starts_and_time_out_with_503() {
    let m = Mgr::start("[model:slow]\nfake-start-ms = 1200\nmax-queued-requests = 8\n[model:never]\nfake-start-ms = 60000\n",
                       "hold-timeout-s = 3\nretry-after-s = 7\n");
    let t0 = Instant::now();
    let hs: Vec<_> = (0..4)
        .map(|i| {
            let port = m.port;
            std::thread::spawn(move || {
                let mm = Mgr { child: None, port, dir: PathBuf::from("/nonexistent"), log: PathBuf::new() };
                let r = mm.post("/v1/chat/completions", json!({"model": "slow", "n": i}));
                std::mem::forget(mm);
                r.status
            })
        })
        .collect();
    std::thread::sleep(Duration::from_millis(300));
    let st = m.status("slow");
    assert_eq!(st["state"], "starting");
    assert_eq!(st["held"], 4);
    for h in hs {
        assert_eq!(h.join().unwrap(), 200);
    }
    assert!(t0.elapsed() >= Duration::from_millis(1100));
    assert_eq!(m.status("slow")["starts"], 1);
    // A start that outlasts hold-timeout-s: 503 with Retry-After, not a 429 or a hang.
    let t0 = Instant::now();
    let r = m.post("/v1/chat/completions", json!({"model": "never"}));
    assert_eq!(r.status, 503);
    assert_eq!(r.headers["retry-after"], "7");
    assert!(String::from_utf8_lossy(&r.body).contains("still starting"));
    assert!(t0.elapsed() >= Duration::from_secs(3) && t0.elapsed() < Duration::from_secs(6));
}

#[test]
fn the_limit_answers_429_past_queued_plus_waiting() {
    let m = Mgr::start("[model:one]\nmax-queued-requests = 1\nmax-waiting-requests = 0\n", "retry-after-429-s = 2\n");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "one"})).status, 200);
    let port = m.port;
    let h = std::thread::spawn(move || {
        let mm = Mgr { child: None, port, dir: PathBuf::from("/nonexistent"), log: PathBuf::new() };
        let r = mm.post("/v1/chat/completions", json!({"model": "one", "fake_delay_ms": 1500}));
        std::mem::forget(mm);
        r.status
    });
    m.wait_for("one in flight", |m| m.status("one")["in_flight"] == 1);
    let r = m.post("/v1/chat/completions", json!({"model": "one"}));
    assert_eq!(r.status, 429);
    assert_eq!(r.headers["retry-after"], "2");
    assert_eq!(h.join().unwrap(), 200);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "one"})).status, 200);
}

#[test]
fn a_worker_that_cannot_bind_its_port_is_started_again_before_any_request_is_refused() {
    // Two starts in a row find their port taken: the same port again, then another; the request
    // that started it waits through both and is served. Four in a row is a failed start.
    let m = Mgr::start("[model:m1]\nfake-bind-fail = 2\n[model:m2]\nfake-bind-fail = 4\n", "start-failure-backoff-s = 30\n");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    let logs = m.logs();
    assert!(logs.contains("starting again (1 of 3)") && logs.contains("starting again (2 of 3)"), "{logs}");
    let st = m.status("m1");
    assert_eq!(st["starts"], 3);
    assert!(st["last_start_failure"].is_null(), "{st}");
    let ports: Vec<&str> = logs.lines().filter(|l| l.contains("[m1]") && l.contains("starting: pid")).collect();
    assert_eq!(ports.len(), 3, "{logs}");
    let port_of = |l: &str| l.split("port ").nth(1).and_then(|r| r.split(':').next()).unwrap_or("").to_string();
    assert_eq!(port_of(ports[0]), port_of(ports[1]), "{logs}");      // the same port once more
    assert_ne!(port_of(ports[1]), port_of(ports[2]), "{logs}");      // then another
    let r = m.post("/v1/chat/completions", json!({"model": "m2"}));
    assert_eq!(r.status, 503);
    assert!(String::from_utf8_lossy(&r.body).contains("could not bind its port"), "{}", String::from_utf8_lossy(&r.body));
}

/// The bind failure is the worker's exit status (the contract's EXIT_CANNOT_BIND), not words in its
/// log: a start that fails for another reason and happens to say "cannot bind" (an engine's
/// "cannot bind its device") is a failed start at once, never three more starts.
#[test]
fn a_failed_start_that_only_says_cannot_bind_is_not_started_again() {
    let m = Mgr::start("[model:m1]\nfake-fail-start = on\nfake-fail-text = E rank 0: cannot bind its device\n", "start-failure-backoff-s = 30\n");
    let r = m.post("/v1/chat/completions", json!({"model": "m1"}));
    assert_eq!(r.status, 503);
    let logs = m.logs();
    assert!(!logs.contains("starting again"), "{logs}");
    assert_eq!(m.status("m1")["starts"], 1, "{logs}");
    assert!(String::from_utf8_lossy(&r.body).contains("cannot bind its device"), "{}", String::from_utf8_lossy(&r.body));
}

#[test]
fn a_crashed_worker_restarts_on_its_next_request_and_a_failing_one_backs_off() {
    let m = Mgr::start("[model:m1]\nmax-queued-requests = 4\n[model:broken]\nfake-fail-start = on\n",
                       "start-failure-backoff-s = 30\n");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    let pid1 = m.status("m1")["pid"].clone();
    let r = m.req("POST", "/upstream/m1/fake/crash", &[("Authorization", &format!("Bearer {KEY}"))], b"");
    assert_eq!(r.status, 502);
    m.wait_for("the crash noticed", |m| m.status("m1")["state"] == "stopped");
    assert_eq!(m.status("m1")["last_exit"]["code"], 3);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    let st = m.status("m1");
    assert_eq!(st["starts"], 2);
    assert_ne!(st["pid"], pid1);

    let r = m.post("/v1/chat/completions", json!({"model": "broken"}));
    assert_eq!(r.status, 503);
    let msg = String::from_utf8_lossy(&r.body).to_string();
    assert!(msg.contains("failed to start") && msg.contains("startup failed on purpose"), "{msg}");
    let t0 = Instant::now();
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "broken"})).status, 503);
    assert!(t0.elapsed() < Duration::from_millis(500), "the backoff answers at once");
    assert_eq!(m.status("broken")["starts"], 1);
}

#[test]
fn admin_paths_are_never_proxied_and_some_paths_never_start_a_worker() {
    let m = Mgr::start(BASIC, "routes = routes.toml\n");
    let auth = [("Authorization", format!("Bearer {KEY}"))];
    let a: Vec<(&str, &str)> = auth.iter().map(|(k, v)| (*k, v.as_str())).collect();
    assert_eq!(m.req("GET", "/upstream/m1/server_info", &a, b"").status, 409);
    assert_eq!(m.status("m1")["state"], "stopped");
    assert_eq!(m.req("GET", "/upstream/m1/admin/mem", &a, b"").status, 403);
    assert_eq!(m.req("POST", "/admin/mem", &a, b"").status, 403);
    assert_eq!(m.status("m1")["state"], "stopped");
    // /upstream starts a worker; aliases work there; then server_info answers.
    assert_eq!(m.req("GET", "/upstream/m1/health", &a, b"").status, 200);
    assert_eq!(m.req("GET", "/upstream/m1/server_info", &a, b"").status, 200);
    assert_eq!(m.req("GET", "/upstream/qwen-edit/server_info", &a, b"").status, 409);
    let run = m.get("/running").json();
    assert_eq!(run["running"][0]["model"], "m1");
    assert_eq!(run["running"][0]["state"], "ready");
    let u = m.req("POST", "/api/models/unload/m1", &a, b"");
    assert_eq!(u.status, 200);
    assert_eq!(m.status("m1")["state"], "stopped");
    assert_eq!(m.get("/running").json()["running"], json!([]));
}

/// Audit 2026-11-16 §3.7: the block was a literal prefix test on the raw path, so a spelling the
/// worker (or anything between) could read as /admin/... went through. Every variant here must be
/// refused by the manager itself (403) and must not start the worker: a 403 from the worker's own
/// loopback guard does not count, the fake worker has none and answers {"reached":"admin"}.
#[test]
fn admin_paths_are_refused_in_every_spelling_and_never_reach_a_worker() {
    let m = Mgr::start(BASIC, "");
    let auth = [("Authorization", format!("Bearer {KEY}")), ("Content-Type", "application/json".to_string())];
    let a: Vec<(&str, &str)> = auth.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let body = br#"{"model":"m1","messages":[]}"#;
    let variants = [
        "/upstream/m1//admin/mem",
        "/upstream/m1///admin//mem",
        "/upstream/m1/%61dmin/mem",
        "/upstream/m1/%2561dmin/mem",
        "/upstream/m1/admin%2Fmem",
        "/upstream/m1/admin%2fmem%2Fpark",
        "/upstream/m1/x/../admin/mem",
        "/upstream/m1/./admin/mem",
        "/upstream/m1/x/%2e%2e/admin/mem",
        "/upstream/m1/x%2F..%2Fadmin/mem",
        "/upstream/m1/%2Fadmin/mem",
        "/upstream/m1/admin",
        "/upstream/m1/admin/",
        "/upstream/m1/admin?x=1",
        "/upstream/m1/Admin/mem",
        "/upstream/m1/admin%5Cmem",
        "//admin/mem",
        "/%61dmin/mem",
        "/admin%2Fmem",
        "/./admin/mem",
        "/v1/../admin/mem/park",
        "/v1/%2e%2e/admin/mem/exit",
        "/v1/..%2Fadmin/mem",
        "/v1//../admin/mem",
    ];
    let mut bad = Vec::new();
    for v in variants {
        for method in ["GET", "POST"] {
            let r = m.req(method, v, &a, if method == "POST" { body } else { b"" });
            let text = String::from_utf8_lossy(&r.body).to_string();
            if r.status != 403 || text.contains("reached") || !text.contains("permission_error") {
                bad.push(format!("{method} {v}: {} {}", r.status, text.trim()));
            }
        }
    }
    let state = m.status("m1")["state"].clone();
    assert!(bad.is_empty(), "not refused by the manager (worker state {state}):\n  {}\n", bad.join("\n  "));
    assert_eq!(state, "stopped", "an /admin variant started the worker");
    // Guard (passes without the fix): ordinary paths still go through, a path that only looks
    // alike is not refused, and a doubled slash elsewhere still reaches the worker.
    assert_eq!(m.req("GET", "/upstream/m1/health", &a, b"").status, 200);
    assert_ne!(m.req("GET", "/upstream/m1/administrator", &a, b"").status, 403);
    assert_ne!(m.req("GET", "/upstream/m1/v1/admin/x", &a, b"").status, 403);
    assert_eq!(m.req("GET", "/upstream/m1//health", &a, b"").status, 200);
}

#[test]
fn hot_cache_a_save_at_exit_is_adopted_by_the_next_start_and_persisted_at_shutdown() {
    let mut m = Mgr::start(BASIC, "");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.get("/upstream/m1/fake/state").json()["adopted_entries"], 0);
    assert_eq!(m.control("/manager/stop?model=m1").status, 200);
    // The fake saved requests + 1 = 3 entries into the chunk the manager gave; the manager kept it.
    let hc = m.status("m1")["hot_cache"].clone();
    assert_eq!(hc["complete"], true, "{hc}");
    assert_eq!(hc["entries"], 3);
    assert_eq!(hc["chunks"], 1);
    assert!(m.logs().contains("hot cache: 3 entries"));
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.get("/upstream/m1/fake/state").json()["adopted_entries"], 3);
    // A crash leaves no save: the previous one stays for the start after.
    let a = format!("Bearer {KEY}");
    m.req("POST", "/upstream/m1/fake/crash", &[("Authorization", &a)], b"");
    m.wait_for("the crash", |m| m.status("m1")["state"] == "stopped");
    assert_eq!(m.status("m1")["hot_cache"]["entries"], 3);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.get("/upstream/m1/fake/state").json()["adopted_entries"], 3);
    // At the manager's stop the hot cache becomes a save file for the next manager's workers.
    let kv = m.dir.join("kv");
    m.stop();
    let files: Vec<_> = std::fs::read_dir(&kv).unwrap().map(|e| e.unwrap().path()).collect();
    assert_eq!(files.len(), 1, "{files:?}");
    assert!(files[0].file_name().unwrap().to_str().unwrap().starts_with("m1."));
    let f = std::fs::File::open(&files[0]).unwrap();
    use std::os::fd::AsRawFd;
    let p = radiance_manager::kvsave::peek(f.as_raw_fd());
    // One request since the restart, plus one.
    assert!(p.complete && p.served == "m1" && p.entries == 2, "{p:?}");
}

/// Audit 2026-11-16 §3.1 (C32). Two overlapping stop causes (a reload's restart and POST
/// /manager/stop; an unload; rung H4; shutdown) each sent SIGTERM, and the second killed the
/// worker in the middle of its exit save. The worker here dies on a second SIGTERM mid-save, as
/// the engine then did, with real signals: the manager must signal a stopping worker once, and
/// every other stop must wait for the same exit.
#[test]
fn a_stopping_worker_is_signalled_once_and_overlapping_stops_wait_for_its_save() {
    let m = Mgr::start("[model:m1]\nfake-save-ms = 1200\nfake-term-twice-dies = on\n", "");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    let a = format!("Bearer {KEY}");
    std::thread::scope(|sc| {
        let first = sc.spawn(|| m.control("/manager/stop?model=m1").status);
        m.wait_for("the save to begin", |m| m.logs().contains("I fake: saving"));
        // Two more causes while it saves.
        let second = sc.spawn(|| m.control("/manager/stop?model=m1").status);
        let third = sc.spawn(|| m.req("POST", "/api/models/unload/m1", &[("Authorization", &a)], b"").status);
        assert_eq!(first.join().unwrap(), 200);
        assert_eq!(second.join().unwrap(), 200);
        assert_eq!(third.join().unwrap(), 200);
    });
    let logs = m.logs();
    let st = m.status("m1");
    assert_eq!(logs.matches("SIGTERM to").count(), 1, "signalled more than once:\n{logs}");
    assert!(!logs.contains("I fake: SIGTERM 2"), "the worker saw a second SIGTERM:\n{logs}");
    assert_eq!(st["state"], "stopped");
    assert_eq!(st["last_exit"]["signal"], Value::Null, "{st}\n{logs}");
    assert_eq!(st["last_exit"]["code"], 0, "{st}\n{logs}");
    assert_eq!(st["hot_cache"]["complete"], true, "{st}\n{logs}");
    assert_eq!(st["hot_cache"]["entries"], 2, "{st}");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.get("/upstream/m1/fake/state").json()["adopted_entries"], 2);
}

/// The other half of C32: the manager escalates to SIGKILL only at the deadline of the first
/// stop (a later stop neither signals again nor extends it), the save the worker was writing is
/// abandoned (its chunks go back to the pool; nothing of it is adopted), and the older save the
/// dead worker had adopted and loaded from is reported as partly consumed, not as complete.
#[test]
fn a_worker_hung_in_its_save_is_killed_at_the_first_stops_deadline_and_its_save_is_abandoned() {
    let m = Mgr::start("[model:m1]\nfake-save-hangs-from = 2\nfake-consume = on\nfake-save-ms = 1\n", "worker-stop-timeout-s = 2");
    // The first worker saves 3 entries; the second adopts them and loads them (punched).
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.control("/manager/stop?model=m1").status, 200);
    assert_eq!(m.status("m1")["hot_cache"]["entries"], 3);
    assert_eq!(m.status("m1")["hot_cache"]["consumed_bytes"].as_u64().unwrap_or(0), 0);
    let pool_before = m.get("/manager/status").json()["manager"]["pool"].clone();
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.get("/upstream/m1/fake/state").json()["adopted_entries"], 3);
    let t0 = Instant::now();
    let (d1, d2) = std::thread::scope(|sc| {
        let first = sc.spawn(|| {
            let r = m.control("/manager/stop?model=m1").status;
            (r, t0.elapsed())
        });
        m.wait_for("the second save to begin", |m| m.logs().matches("I fake: saving").count() == 2);
        std::thread::sleep(Duration::from_millis(900));
        let second = sc.spawn(|| {
            let r = m.control("/manager/stop?model=m1").status;
            (r, t0.elapsed())
        });
        (first.join().unwrap(), second.join().unwrap())
    });
    assert_eq!((d1.0, d2.0), (200, 200));
    let logs = m.logs();
    let st = m.status("m1");
    // One SIGTERM for each of the two stops of this test, never a second to the hung worker.
    assert_eq!(logs.matches("SIGTERM to").count(), 2, "{logs}");
    assert!(!logs.contains("I fake: SIGTERM 2"), "{logs}");
    assert_eq!(logs.matches(": SIGKILL").count(), 1, "{logs}");
    // Killed at the first stop's deadline (2 s), not 2 s after the later stop (2.9 s+).
    assert!(d1.1 >= Duration::from_millis(1900) && d1.1 < Duration::from_millis(2700), "first stop took {:?}\n{logs}", d1.1);
    assert!(d2.1 < Duration::from_millis(2700), "the later stop extended the deadline: {:?}\n{logs}", d2.1);
    assert_eq!(st["last_exit"]["signal"], 9, "{st}");
    // The abandoned save: said so, its chunks back in the pool, and not what the status shows.
    assert!(logs.contains("its exit save was not completed"), "{logs}");
    let pool_after = m.get("/manager/status").json()["manager"]["pool"].clone();
    assert!(pool_before["held"].as_u64().is_some());
    assert_eq!(pool_after["held"], pool_before["held"], "{pool_before} -> {pool_after}");
    // The older save: still the header of 3 entries, but its records were loaded by the dead
    // worker; the manager says so instead of presenting it as a complete save.
    let hc = st["hot_cache"].clone();
    assert_eq!(hc["entries"], 3, "{hc}");
    assert!(hc["consumed_bytes"].as_u64().unwrap_or(0) >= 3 * 4096, "{hc}");
    assert_eq!(hc["complete"], false, "{hc}");
    assert!(logs.contains("already loaded by the worker that ended"), "{logs}");
}

/// Audit 2026-11-16 §3.2 (E54). The 3e ledger key was computed from radiance.conf and the
/// binary's mtime as they are *now*, not as they were when the worker started. After any relink
/// of the engine (many times a day here), or a reload that changes the worker's options while its
/// restart waits for it to be idle, the running worker's UNMAPPED addressed a key that does not
/// exist (a park freed nothing) and its restore's ASK made a second set of blocks beside the
/// first. The real manager and control socket; the HSA calls are the ledger's fake.
#[test]
fn vram_blocks_stay_keyed_by_the_workers_start_across_a_relink_and_a_pending_reload() {
    // Its own copy of the worker binary, so "relinking" it disturbs no other test.
    let bin = std::env::temp_dir().join(format!("rm-e2e-worker-{}", std::process::id()));
    copy_exe(env!("CARGO_BIN_EXE_radiance-fake-worker"), &bin);
    let m = Mgr::start_env("[model:m1]\nfake-vram-blocks = 4\nmax-queued-requests = 4\n",
                           &format!("vram-blocks = on\nworker-binary = {}", bin.display()),
                           &[("RADIANCE_MANAGER_FAKE_HSA", "1")]);
    const BLOCK: u64 = 2 << 20;
    let a = format!("Bearer {KEY}");
    let fake = |p: &str| m.req("GET", &format!("/upstream/m1/fake/vram/{p}"), &[("Authorization", &a)], b"").json()["got"].clone();
    let vram = |m: &Mgr| m.get("/manager/status").json()["manager"]["vram_blocks"].clone();
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    m.wait_for("the blocks", |m| vram(m)["held_bytes"] == 4 * BLOCK);
    assert_eq!(vram(&m)["keys"], 1);
    let pid = m.status("m1")["pid"].clone();

    // 1. The engine is relinked under the running worker (ninja -C build).
    // As the linker does: a new file renamed over the running one (a later modification time).
    std::thread::sleep(Duration::from_millis(20));
    let relinked = bin.with_extension("new");
    copy_exe(env!("CARGO_BIN_EXE_radiance-fake-worker"), &relinked);
    std::fs::rename(&relinked, &bin).unwrap();
    // A park: the worker unmapped and flushed block 0. The manager must release it.
    assert_eq!(fake("unmapped"), 1);
    m.wait_for("the unmapped block's release after a relink", |m| vram(m)["held_bytes"] == 3 * BLOCK);
    // The restore asks for it again: the same key gets it back, no second set.
    assert_eq!(fake("ask"), 1);
    assert_eq!(vram(&m)["held_bytes"], 4 * BLOCK, "{}", vram(&m));
    assert_eq!(vram(&m)["keys"], 1, "the restore's ask made a second key: {}", vram(&m));
    assert_eq!(fake("filled"), 1);

    // 2. A reload changes its options while it is busy: the restart is pending, it still runs.
    let port = m.port;
    let h = std::thread::spawn(move || {
        let mm = Mgr { child: None, port, dir: PathBuf::from("/nonexistent"), log: PathBuf::new() };
        let r = mm.post("/v1/chat/completions", json!({"model": "m1", "fake_delay_ms": 1500}));
        std::mem::forget(mm);
        r.status
    });
    m.wait_for("m1 busy", |m| m.status("m1")["in_flight"] == 1);
    let conf = std::fs::read_to_string(m.dir.join("radiance.conf")).unwrap();
    std::fs::write(m.dir.join("radiance.conf"), conf.replacen("max-queued-requests = 4", "max-queued-requests = 6", 1)).unwrap();
    assert_eq!(m.control("/manager/reload").status, 200);
    assert_eq!(m.status("m1")["restart_pending"], true);
    assert_eq!(m.status("m1")["pid"], pid);
    assert_eq!(fake("unmapped"), 1);
    m.wait_for("the unmapped block's release with a restart pending", |m| vram(m)["held_bytes"] == 3 * BLOCK);
    assert_eq!(fake("ask"), 1);
    assert_eq!(vram(&m)["held_bytes"], 4 * BLOCK, "{}", vram(&m));
    assert_eq!(vram(&m)["keys"], 1, "{}", vram(&m));
    assert_eq!(h.join().unwrap(), 200);

    // 3. The restart (new options, new binary time) is another key: the old blocks are released
    // when it asks, and it loads fresh, as before.
    m.wait_for("m1 restarted", |m| {
        let s = m.status("m1");
        s["state"] == "ready" && s["pid"] != pid
    });
    m.wait_for("the new start's blocks", |m| vram(m)["held_bytes"] == 4 * BLOCK && vram(m)["keys"] == 1);
    assert!(m.logs().matches("vram blocks: 4 of 4, fresh").count() == 2, "{}", m.logs());
    let _ = std::fs::remove_file(&bin);
}

/// Scenario S7 (docs/MEMORY_PRESSURE.md §12.5), a victim: `kill -9` of a worker the claim is waiting
/// on. Its memory comes back when the driver frees it; the claim must be granted from the card's
/// free memory then (not wait out its timeout on a dead engine), nothing of the dead worker stays
/// held (its pool chunks go back, it is not left yielding), and its next request starts it again.
#[test]
fn s7_a_victim_killed_while_a_claim_waits_on_it_frees_the_claim_and_restarts_on_its_next_request() {
    let dir = fake_card("s7v", 32, 30);
    let m = Mgr::start(
        &format!("[global]\nmem-device = {}\n[model:m1]\nmax-queued-requests = 4\nfake-vram-gib = 20\nfake-vram-class = weights\nfake-layer-copy-mib = 2\n\
                  [model:m2]\nmem-claim-timeout = 30\nfake-claim-gib = 8\n", dir.display()),
        "mem-credit-wait-extra-ms = 500\nmem-yield-after-ms = 60000\n",
    );
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    m.wait_for("m1's layer chunks", |m| m.status("m1")["layer_copy_chunks"] == 2);
    let held0 = m.get("/manager/status").json()["manager"]["pool"]["held"].as_u64().unwrap();
    let pid = m.status("m1")["pid"].as_i64().unwrap() as i32;
    std::thread::scope(|sc| {
        // m1 is busy for 20 s: the claim can take nothing of it and waits.
        let slow = sc.spawn(|| m.post("/v1/chat/completions", json!({"model": "m1", "fake_delay_ms": 20000})).status);
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
        m.wait_for("the claim waiting on m1", |m| m.get("/manager/status").json()["manager"]["arbiter"]["arbitrating"] == 1);
        std::thread::sleep(Duration::from_millis(500));
        assert!(!m.logs().contains("claim answered:"), "{}", m.logs());
        // kill -9; the driver frees its 20 GiB.
        let t0 = Instant::now();
        unsafe { libc::kill(pid, libc::SIGKILL) };
        std::fs::write(dir.join("mem_info_vram_used"), (10u64 << 30).to_string()).unwrap();
        m.wait_for("the claim answered", |m| m.logs().contains("claim answered:"));
        assert!(m.logs().contains("claim answered: GRANT"), "{}", m.logs());
        assert!(t0.elapsed() < Duration::from_secs(10), "the claim waited {:?} on a dead engine", t0.elapsed());
        // The request it was serving ends in an error, not a hang.
        assert!(slow.join().unwrap() >= 500);
    });
    // Nothing of the dead worker is left held.
    m.wait_for("m1 stopped", |m| m.status("m1")["state"] == "stopped");
    let st = m.status("m1");
    assert_eq!(st["layer_copy_chunks"], 0, "{st}");
    assert!(st["yielding"].is_null(), "{st}");
    assert_eq!(st["in_flight"], 0, "{st}");
    assert_eq!(st["last_exit"]["signal"], 9, "{st}");
    let held1 = m.get("/manager/status").json()["manager"]["pool"]["held"].as_u64().unwrap();
    assert_eq!(held1, held0 - 2, "its two layer-copy chunks went back to the pool");
    assert_eq!(m.get("/manager/status").json()["manager"]["arbiter"]["arbitrating"], 0);
    // The survivor serves, and the dead one starts again on its next request.
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.status("m1")["starts"], 2);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Scenario S7, the demander: `kill -9` of the claimer in the middle of its arbitration. The claim
/// dies with it at once (it does not run on to its timeout for a process that is gone), the
/// engine that had yielded for it admits its held requests again, no grant is left counted, and
/// the claimer's next start claims afresh.
#[test]
fn s7_a_claimer_killed_mid_arbitration_leaves_no_claim_no_yield_and_no_grant_behind() {
    let dir = fake_card("s7c", 32, 30);
    let m = Mgr::start(
        &format!("[global]\nmem-device = {}\n[model:m1]\nmax-queued-requests = 4\nfake-vram-gib = 20\nfake-vram-class = weights\n\
                  [model:m2]\nmem-claim-timeout = 60\nfake-claim-gib = 8\n", dir.display()),
        "mem-credit-wait-extra-ms = 500\n",
    );
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    std::thread::sleep(Duration::from_millis(300));
    std::thread::scope(|sc| {
        // m1 serves a 4 s request: the claim makes it yield and waits for the request to end.
        let slow = sc.spawn(|| m.post("/v1/chat/completions", json!({"model": "m1", "fake_delay_ms": 4000})).status);
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
        m.wait_for("m1 yielding", |m| !m.status("m1")["yielding"].is_null());
        // A request for m1 is held while it yields.
        let held = sc.spawn(|| (Instant::now(), m.post("/v1/chat/completions", json!({"model": "m1"})).status, Instant::now()));
        m.wait_for("held", |m| m.status("m1")["held"] == 1);
        // kill -9 the claimer.
        let pid = m.status("m2")["pid"].as_i64().unwrap() as i32;
        let t0 = Instant::now();
        unsafe { libc::kill(pid, libc::SIGKILL) };
        m.wait_for("the yield ended", |m| m.status("m1")["yielding"].is_null());
        assert!(t0.elapsed() < Duration::from_secs(3), "m1 yielded {:?} for a dead claimer", t0.elapsed());
        let (_, status, done) = held.join().unwrap();
        assert_eq!(status, 200);
        assert!(done.duration_since(t0) < Duration::from_secs(8), "the held request waited for the dead claim");
        assert_eq!(slow.join().unwrap(), 200);
    });
    let mg = m.get("/manager/status").json()["manager"].clone();
    assert_eq!(mg["arbiter"]["arbitrating"], 0, "{mg}");
    assert_eq!(mg["arbiter"]["committing"], 0, "{mg}");
    assert!(m.logs().contains("its claimer is gone"), "{}", m.logs());
    assert!(!m.logs().contains("park order"), "{}", m.logs());
    // m1 was never parked: its memory is where it was.
    let used: u64 = std::fs::read_to_string(dir.join("mem_info_vram_used")).unwrap().trim().parse().unwrap();
    assert_eq!(used, 30u64 << 30);
    // The claimer starts again and its claim is arbitrated afresh.
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    m.wait_for("the new claim answered", |m| m.logs().contains("claim answered: GRANT"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Scenario S9 (docs/MEMORY_PRESSURE.md §12.5), as the manager has it: the pool is exhausted (the
/// manager keeps nothing on disk: its "spill" is the host-RAM pool). Every further ask is refused
/// with nothing, and nobody stops serving: a worker asking for layer-copy room gets none and
/// serves (its restores read the file), a save at exit finds no room and goes to the directory, a
/// directory that cannot be written loses the save and nothing else, the refusals are counted, and
/// the chunks another worker holds are not taken from it for any of this.
#[test]
fn s9_an_exhausted_pool_refuses_every_ask_and_every_worker_keeps_serving() {
    let m = Mgr::start(
        "[model:m1]\nfake-layer-copy-mib = 2\nfake-refuse-layer-reclaim = on\n[model:m2]\nfake-layer-copy-mib = 1\nfake-save-entries = 600\n",
        "hot-cache-pool-initial-mib = 2\nhot-cache-pool-max-mib = 2\n",
    );
    m.wait_for("the pool filled", |m| m.get("/manager/status").json()["manager"]["pool"]["chunks"] == 2);
    // m1 takes the whole pool for its layer copies.
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    m.wait_for("m1's chunks", |m| m.status("m1")["layer_copy_chunks"] == 2);
    let pool = |m: &Mgr| m.get("/manager/status").json()["manager"]["pool"].clone();
    assert_eq!(pool(&m)["free_faulted"], 0);
    // m2 asks for layer-copy room: none, and it serves.
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    m.wait_for("m2 asked", |m| m.logs().contains("[m2] I fake: holding 0 layer-copy chunks"));
    assert_eq!(m.status("m2")["layer_copy_chunks"], 0);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    m.wait_for("donor refused reclaim", |m| m.logs().contains("layer copies: reclaim refused or timed out"));
    // m2 stops: its save finds no room and goes to the directory; the refusal is counted.
    assert_eq!(m.control("/manager/stop?model=m2").status, 200);
    assert_eq!(std::fs::read_to_string(m.dir.join("kv/m2.dir-saved")).ok().as_deref(), Some("no-room"));
    assert!(m.status("m2")["hot_cache"].is_null());
    assert!(pool(&m)["refused"].as_u64().unwrap() >= 1, "{}", pool(&m));
    let t = String::from_utf8_lossy(&m.get("/metrics").body).to_string();
    assert!(t.lines().any(|l| l.starts_with("radiance_manager_pool_refused_total ") && l.split(' ').nth(1).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0) >= 1.0), "{t}");
    // m1 kept what it held, and serves.
    assert_eq!(m.status("m1")["layer_copy_chunks"], 2);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.status("m1")["starts"], 1);
    // The directory itself cannot be written (a file stands where it should be): the next save is
    // lost, the worker still stops cleanly, starts again and serves.
    std::fs::remove_dir_all(m.dir.join("kv")).unwrap();
    std::fs::write(m.dir.join("kv"), b"not a directory").unwrap();
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    assert_eq!(m.control("/manager/stop?model=m2").status, 200);
    m.wait_for("m2 stopped", |m| m.status("m2")["state"] == "stopped");
    assert_eq!(m.status("m2")["last_exit"]["code"], 0, "{}", m.status("m2"));
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    assert_eq!(m.get("/upstream/m2/fake/state").json()["adopted_entries"], 0);
}

/// The manager's extent table, as it is (audit E56; docs/MANAGER.md §12 "The table"). It is a
/// mirror of what each worker last pushed: an `EVENT extents` carries the worker's whole table and
/// replaces the mirror's copy (it is never merged into it). The arbiter does not plan from the
/// mirror: at plan time it reads each other worker's own report (GET /admin/mem, for which the
/// engine accounts afresh), because a pushed view is as old as the engine's last accounting pass.
/// Here the worker's events say 4 GiB, then 6 GiB, of idle KV while its report says 20 GiB: the
/// status shows the events' figure (6, not 10), and an 8 GiB claim is served by a park order,
/// which only the report's 20 GiB can cover.
#[test]
fn the_extent_table_mirrors_whole_events_and_the_arbiter_plans_from_fresh_reports() {
    let dir = fake_card("table", 32, 30);
    let m = Mgr::start(
        &format!("[global]\nmem-device = {}\n[model:m1]\nfake-vram-gib = 20\nfake-event-gib = 4,6\n[model:m2]\nmem-claim-timeout = 5\nfake-claim-gib = 8\n", dir.display()),
        "mem-credit-wait-extra-ms = 500\n",
    );
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    let kv = |m: &Mgr| m.status("m1")["view"]["resident_by_class"]["cls1"].as_i64();
    m.wait_for("the first event mirrored", |m| kv(m) == Some(4 << 30));
    // The second event replaces the first: 6 GiB, one extent, not 10 GiB in two.
    m.wait_for("the second event replaces it", |m| kv(m) == Some(6 << 30));
    assert_eq!(m.status("m1")["view"]["extents"], 1);
    let age = m.status("m1")["view"]["age_ms"].as_u64().unwrap();
    assert!(age < 5000, "{age}");
    // The claim: 8 GiB on a card with 2 free. The mirror's 6 GiB could not cover it; the report's
    // 20 GiB does.
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    m.wait_for("the claim answered", |m| m.logs().contains("claim answered:"));
    let logs = m.logs();
    assert!(logs.contains("claim answered: GRANT"), "{logs}");
    assert!(logs.contains("park order"), "{logs}");
    // The mirror still holds what the worker last pushed: it is not edited by the arbiter.
    assert_eq!(kv(&m), Some(6 << 30));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// GET /metrics on the manager (audit C37): each series moves when its event happens. A worker
/// starts (state, starts); its extents arrive (resident bytes by class); a claim is arbitrated with
/// a park order (claims, orders, freed bytes); the card fills (pressure, free, headroom); a worker
/// stops with a save (pool chunks held, hot cache bytes).
#[test]
fn manager_metrics_move_with_their_events() {
    let dir = fake_card("metrics", 32, 30);
    let m = Mgr::start(
        &format!("[global]\nmem-device = {}\n[model:m1]\nfake-vram-gib = 20\n[model:m2]\nfake-claim-gib = 8\n", dir.display()),
        "mem-credit-wait-extra-ms = 500\nmem-pressure-poll-ms = 20\n",
    );
    let metric = |m: &Mgr, line: &str| -> Option<f64> {
        let t = String::from_utf8_lossy(&m.get("/metrics").body).to_string();
        t.lines().find(|l| l.starts_with(line) && l[line.len()..].starts_with(' ')).and_then(|l| l[line.len()..].trim().parse().ok())
    };
    let dev = dir.to_str().unwrap().to_string();
    // Before anything: both workers stopped, no claim, no order.
    assert_eq!(metric(&m, "radiance_manager_worker_state{model=\"m1\",state=\"stopped\"}"), Some(1.0));
    assert_eq!(metric(&m, "radiance_manager_worker_starts_total{model=\"m1\"}"), Some(0.0));
    assert_eq!(metric(&m, "radiance_manager_claims_total{result=\"granted\"}"), Some(0.0));
    assert_eq!(metric(&m, "radiance_manager_orders_total{kind=\"park\",result=\"ok\"}"), Some(0.0));
    assert_eq!(metric(&m, "radiance_manager_park_freed_bytes_total"), Some(0.0));
    let r = m.get("/metrics");
    assert_eq!(r.status, 200);
    assert!(r.headers.get("content-type").map(|c| c.starts_with("text/plain")).unwrap_or(false), "{:?}", r.headers);

    // m1 starts and pushes its extents.
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(metric(&m, "radiance_manager_worker_state{model=\"m1\",state=\"ready\"}"), Some(1.0));
    assert_eq!(metric(&m, "radiance_manager_worker_state{model=\"m1\",state=\"stopped\"}"), Some(0.0));
    assert_eq!(metric(&m, "radiance_manager_worker_starts_total{model=\"m1\"}"), Some(1.0));
    m.wait_for("m1's extents", |m| metric(m, "radiance_manager_worker_resident_bytes{model=\"m1\",class=\"kv_idle\"}") == Some((20u64 << 30) as f64));
    // The card is full (2 GiB free of 32, more than the watermark): no pressure yet; then within it.
    let level = format!("rad_mem_pressure_level{{tier=\"vram\",device=\"{dev}\"}}");
    m.wait_for("pressure none", |m| metric(m, &level) == Some(0.0));
    assert_eq!(metric(&m, &format!("rad_mem_tier_free_bytes{{tier=\"vram\",device=\"{dev}\"}}")), Some((2u64 << 30) as f64));
    assert_eq!(metric(&m, &format!("rad_mem_tier_headroom_bytes{{tier=\"vram\",device=\"{dev}\"}}")), Some(((2u64 << 30) - (256 << 20)) as f64));

    // m2's claim for 8 GiB: a park order to m1, the claim granted.
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    m.wait_for("the claim answered", |m| m.logs().contains("claim answered: GRANT"));
    assert_eq!(metric(&m, "radiance_manager_claims_total{result=\"granted\"}"), Some(1.0));
    assert_eq!(metric(&m, "radiance_manager_claims_total{result=\"refused\"}"), Some(0.0));
    assert!(metric(&m, "radiance_manager_orders_total{kind=\"park\",result=\"ok\"}").unwrap() >= 1.0);
    assert!(metric(&m, "radiance_manager_park_freed_bytes_total").unwrap() >= (6u64 << 30) as f64);

    // The card fills past the reserve: high.
    std::fs::write(dir.join("mem_info_vram_used"), ((32u64 << 30) - (100 << 20)).to_string()).unwrap();
    m.wait_for("pressure high", |m| metric(m, &level) == Some(2.0));

    // m1 stops with its save: the pool holds its chunks, the hot cache has bytes.
    let held0 = metric(&m, "radiance_manager_pool_chunks{state=\"held\"}").unwrap();
    assert_eq!(m.control("/manager/stop?model=m1").status, 200);
    m.wait_for("the save held", |m| metric(m, "radiance_manager_pool_chunks{state=\"held\"}").unwrap() > held0);
    assert!(metric(&m, "radiance_manager_hot_cache_bytes").unwrap() > 0.0);
    assert_eq!(metric(&m, "radiance_manager_worker_pool_chunks{model=\"m1\",purpose=\"kv\"}"), Some(1.0));
    assert_eq!(metric(&m, "radiance_manager_worker_state{model=\"m1\",state=\"stopped\"}"), Some(1.0));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// docs/MANAGER.md §14, step 4: the arbitration's thresholds are the manager's own [manager] keys.
/// A reserve of 8 GiB there leaves 20 GiB of a card with 28 free, so a claim for 24 GiB that the
/// default reserve would grant on sight has nothing to park and is refused at its timeout.
#[test]
fn the_arbiters_thresholds_are_the_managers_keys_not_the_claimers_options() {
    let dir = fake_card("thr", 32, 4);
    let conf = format!("[global]\nmem-device = {}\n[model:m2]\nmem-claim-timeout = 2\nfake-claim-gib = 24\n", dir.display());
    {
        let m = Mgr::start(&conf, "");
        assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
        m.wait_for("the claim answered", |m| m.logs().contains("claim answered:"));
        assert!(m.logs().contains("claim answered: GRANT"), "{}", m.logs());
    }
    let m = Mgr::start(&conf, "mem-vram-reserve-mib = 8192\n");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    m.wait_for("the claim answered", |m| m.logs().contains("claim answered:"));
    assert!(m.logs().contains("claim answered: REFUSE"), "{}", m.logs());
    // The worker was told the same reserve, to size itself by.
    let args = m.get("/upstream/m2/fake/state").json()["args"].clone();
    let args: Vec<&str> = args.as_array().unwrap().iter().filter_map(|a| a.as_str()).collect();
    let at = args.iter().position(|a| *a == "--vram-reserve-mib").expect("--vram-reserve-mib");
    assert_eq!(args[at + 1], "8192");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Every worker has a manager, the hot cache on or off: it is told so (--manager-link), its claim
/// is arbitrated (`mem-manager = off` and `hot-cache = off` used to start engines that claimed from
/// nobody), and it is told the card's pressure level before it serves and when it changes.
#[test]
fn every_worker_is_managed_arbitrated_and_told_the_pressure_with_the_hot_cache_off() {
    let dir = fake_card("pressure", 32, 4);
    let m = Mgr::start(
        &format!("[global]\nmem-device = {}\n[model:m2]\nfake-claim-gib = 2\n", dir.display()),
        "hot-cache = off\nmem-pressure-poll-ms = 20\n",
    );
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    let st = m.get("/upstream/m2/fake/state").json();
    assert!(st["args"].as_array().unwrap().iter().any(|a| a == "--manager-link"), "{st}");
    m.wait_for("the claim answered", |m| m.logs().contains("claim answered:"));
    assert!(m.logs().contains("claim answered: GRANT"), "{}", m.logs());
    // 28 GiB free of 32: no pressure, said at the handshake.
    m.wait_for("the first pressure line", |m| m.get("/upstream/m2/fake/state").json()["pressure"][0] == "vram none");
    // The card fills to within the watermark (0.96 GiB) of the reserve (256 MiB): low. Past the
    // reserve: high. And back.
    let used = |b: u64| std::fs::write(dir.join("mem_info_vram_used"), b.to_string()).unwrap();
    used((32u64 << 30) - (800 << 20));
    m.wait_for("low", |m| m.get("/upstream/m2/fake/state").json()["pressure"].as_array().unwrap().last().unwrap() == "vram low");
    used((32u64 << 30) - (100 << 20));
    m.wait_for("high", |m| m.get("/upstream/m2/fake/state").json()["pressure"].as_array().unwrap().last().unwrap() == "vram high");
    used(4u64 << 30);
    m.wait_for("none again", |m| m.get("/upstream/m2/fake/state").json()["pressure"].as_array().unwrap().last().unwrap() == "vram none");
    assert_eq!(m.get("/manager/status").json()["manager"]["pressure"][dir.to_str().unwrap()], "none");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The live failure of 11-16 03:30, end to end (E54): a worker's weights are on the manager's
/// blocks; the engine binary is relinked under it; another worker's claim needs that memory. The
/// manager orders the park, the worker unmaps its blocks and reports UNMAPPED, the manager must
/// release them (the card's free memory rises) and grant the claim. With the ledger key moved by
/// the relink the report was ignored, the card stayed full and the claim was refused (in
/// production after 120 s; krea2 could not start). The fake card's "used" is what the manager's
/// blocks hold: only the manager's release frees it.
#[test]
fn after_a_relink_a_park_of_a_worker_on_blocks_frees_the_card_and_the_claim_is_granted() {
    let card = fake_card("e54park", 10, 0);
    let bin = std::env::temp_dir().join(format!("rm-e2e-worker-park-{}", std::process::id()));
    copy_exe(env!("CARGO_BIN_EXE_radiance-fake-worker"), &bin);
    // m1: 8 GiB of weights on 16 blocks of 512 MiB. m2 claims 6 GiB of a 10 GiB card.
    let m = Mgr::start_env(
        &format!("[global]\nmem-device = {}\n\
                  [model:m1]\nfake-vram-gib = 8\nfake-vram-class = weights\nfake-vram-blocks = 16\nfake-vram-block-mib = 512\n\
                  [model:m2]\nmem-claim-timeout = 4\nfake-claim-gib = 6\n", card.display()),
        &format!("vram-blocks = on\nmem-credit-wait-extra-ms = 500\nworker-binary = {}", bin.display()),
        &[("RADIANCE_MANAGER_FAKE_HSA", card.to_str().unwrap())]);
    let used = || std::fs::read_to_string(card.join("mem_info_vram_used")).unwrap().trim().parse::<u64>().unwrap();
    let vram = |m: &Mgr| m.get("/manager/status").json()["manager"]["vram_blocks"].clone();
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    m.wait_for("m1's blocks on the card", |m| vram(m)["held_bytes"] == 8u64 << 30);
    assert_eq!(used(), 8u64 << 30);
    std::thread::sleep(Duration::from_millis(300));
    // The relink (a new file renamed over the running one).
    let relinked = bin.with_extension("new");
    copy_exe(env!("CARGO_BIN_EXE_radiance-fake-worker"), &relinked);
    std::fs::rename(&relinked, &bin).unwrap();
    // m2 starts and claims 6 GiB: 2 GiB are free, so m1's layers must park.
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    m.wait_for("the claim answered", |m| m.logs().contains("claim answered:"));
    let logs = m.logs();
    assert!(logs.contains("park order"), "{logs}");
    assert!(logs.contains("released (the worker unmapped them)"), "the manager ignored UNMAPPED after the relink:\n{logs}");
    assert!(used() <= 4u64 << 30, "the park freed nothing on the card: used {} GiB\n{logs}", used() >> 30);
    assert!(logs.contains("claim answered: GRANT"), "{logs}");
    assert_eq!(vram(&m)["held_bytes"].as_u64().unwrap(), used(), "{}", vram(&m));
    assert_eq!(vram(&m)["keys"], 1);
    let _ = std::fs::remove_file(&bin);
    let _ = std::fs::remove_dir_all(&card);
}

#[test]
fn hot_cache_off_passes_no_descriptors() {
    let m = Mgr::start(BASIC, "hot-cache = off\n");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.get("/upstream/m1/fake/state").json()["adopted_entries"], -1);
    assert!(!m.logs().contains("--mem-kv-hot-cache"));
}

#[test]
fn reload_restarts_only_workers_whose_options_changed_and_only_when_idle() {
    let m = Mgr::start("[model:a]\nmax-queued-requests = 4\n[model:b]\nmax-queued-requests = 4\n", "");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "a"})).status, 200);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "b"})).status, 200);
    let (pa, pb) = (m.status("a")["pid"].clone(), m.status("b")["pid"].clone());
    // A long request on `a` keeps it busy across the reload.
    let port = m.port;
    let h = std::thread::spawn(move || {
        let mm = Mgr { child: None, port, dir: PathBuf::from("/nonexistent"), log: PathBuf::new() };
        let r = mm.post("/v1/chat/completions", json!({"model": "a", "fake_delay_ms": 1500}));
        std::mem::forget(mm);
        r.status
    });
    m.wait_for("a busy", |m| m.status("a")["in_flight"] == 1);
    let conf = std::fs::read_to_string(m.dir.join("radiance.conf")).unwrap();
    let conf = conf.replacen("[model:a]\nmax-queued-requests = 4", "[model:a]\nmax-queued-requests = 6", 1)
        + "[manager]\nroutes = ab.toml\n";   // a routing change, applied at once
    std::fs::write(m.dir.join("ab.toml"), "[bee]\nmodel = \"b\"\n").unwrap();
    std::fs::write(m.dir.join("radiance.conf"), conf.clone()).unwrap();
    let r = m.control("/manager/reload");
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    assert!(r.json()["msg"].as_str().unwrap().contains("restart when idle: a"));
    // Routing applies at once; `a` keeps serving until idle, then restarts; `b` never does.
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "bee"})).json()["model"], "b");
    assert_eq!(m.status("a")["restart_pending"], true);
    assert_eq!(m.status("a")["pid"], pa);
    assert_eq!(h.join().unwrap(), 200);
    m.wait_for("a restarted", |m| {
        let s = m.status("a");
        s["state"] == "ready" && s["pid"] != pa
    });
    assert_eq!(m.status("a")["limit"], 6);
    assert_eq!(m.status("a")["starts"], 2);
    assert_eq!(m.status("b")["pid"], pb);
    assert_eq!(m.status("b")["starts"], 1);
    // A configuration that does not load is refused whole; the running one stays.
    let conf = std::fs::read_to_string(m.dir.join("radiance.conf")).unwrap();
    std::fs::write(m.dir.join("radiance.conf"), conf.clone() + "[model:c]\nbad-option = 1\n").unwrap();
    let r = m.control("/manager/reload");
    assert_eq!(r.status, 422);
    assert!(String::from_utf8_lossy(&r.body).contains("bad-option"));
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "bee"})).status, 200);
    // SIGHUP reloads too.
    std::fs::write(m.dir.join("ab.toml"), "[bee]\nmodel = \"b\"\n[ay]\nmodel = \"a\"\n").unwrap();
    std::fs::write(m.dir.join("radiance.conf"), &conf).unwrap();   // the good file again
    unsafe { libc::kill(m.child.as_ref().unwrap().id() as i32, libc::SIGHUP) };
    m.wait_for("the SIGHUP reload", |m| m.post("/v1/chat/completions", json!({"model": "ay"})).status == 200);
    assert_eq!(m.status("a")["starts"], 2);
}

#[test]
fn rolling_restart_restarts_running_workers_one_at_a_time() {
    let m = Mgr::start("[model:a]\n[model:b]\n[model:c]\n", "");
    m.post("/v1/chat/completions", json!({"model": "a"}));
    m.post("/v1/chat/completions", json!({"model": "b"}));
    let (pa, pb) = (m.status("a")["pid"].clone(), m.status("b")["pid"].clone());
    assert_eq!(m.control("/manager/restart").status, 202);
    m.wait_for("both restarted", |m| {
        let (a, b) = (m.status("a"), m.status("b"));
        a["starts"] == 2 && b["starts"] == 2 && a["state"] == "ready" && b["state"] == "ready"
    });
    assert_ne!(m.status("a")["pid"], pa);
    assert_ne!(m.status("b")["pid"], pb);
    assert_eq!(m.status("c")["state"], "stopped"); // never loaded by a restart
    assert_eq!(m.status("c")["starts"], 0);
    m.wait_for("done", |m| m.get("/manager/status").json()["manager"]["rolling_restart"] == false);
    // Only from loopback; this test is loopback, so check the route exists for a model.
    assert_eq!(m.control("/manager/restart?model=nope").status, 404);
}

#[test]
fn a_worker_build_with_another_protocol_is_refused() {
    let m = Mgr::start_env(BASIC, "", &[("FAKE_PROTOCOL", "99")]);
    let r = m.post("/v1/chat/completions", json!({"model": "m1"}));
    assert_eq!(r.status, 503);
    let msg = String::from_utf8_lossy(&r.body).to_string();
    assert!(msg.contains("protocol 99") && msg.contains("rebuild"), "{msg}");
    assert_eq!(m.status("m1")["starts"], 0);
}

#[test]
fn logs_carry_the_worker_prefix_and_stream() {
    let m = Mgr::start(BASIC, "");
    m.post("/v1/chat/completions", json!({"model": "m1"}));
    assert!(m.logs().contains("[m1] I fake worker m1"));
    let t = String::from_utf8_lossy(&m.get("/logs?model=m1&lines=50").body).to_string();
    assert!(t.contains("[m1] [manager] ready in"));
    // /logs/stream/upstream: the tail, then live lines.
    let mut s = TcpStream::connect(("127.0.0.1", m.port)).unwrap();
    write!(s, "GET /logs/stream/upstream HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {KEY}\r\n\r\n").unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut rd = BufReader::new(s);
    let mut seen = String::new();
    let t0 = Instant::now();
    while !seen.contains("fake worker m1") && t0.elapsed() < Duration::from_secs(5) {
        let mut l = String::new();
        if rd.read_line(&mut l).unwrap_or(0) == 0 {
            break;
        }
        seen += &l;
    }
    assert!(seen.contains("fake worker m1"), "{seen}");
}

#[test]
fn a_crashed_manager_takes_its_workers_down_and_they_save_to_the_directory() {
    let mut m = Mgr::start(BASIC, "");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    let pid = m.status("m1")["pid"].as_i64().unwrap() as i32;
    let mut c = m.child.take().unwrap();
    c.kill().unwrap(); // SIGKILL: no shutdown, no persist
    c.wait().unwrap();
    // PDEATHSIG stops the worker; with SIGPIPE ignored it survives logging into the dead pipe
    // and takes the directory path.
    let t0 = Instant::now();
    while unsafe { libc::kill(pid, 0) } == 0 {
        assert!(t0.elapsed() < Duration::from_secs(10), "the worker outlived its manager");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(std::fs::read_to_string(m.dir.join("kv/m1.dir-saved")).ok().as_deref(), Some("orphan"),
               "the orphan did not save to the directory");
}

#[test]
fn hot_cache_a_worker_that_leaves_on_its_own_hands_its_save_over_after_asking() {
    // An exit order from the memory board (rung 4): the manager sent no STOP; the worker asks
    // and the living manager answers, so the save goes into the hot cache.
    let m = Mgr::start(BASIC, "");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    let a = format!("Bearer {KEY}");
    m.req("POST", "/upstream/m1/fake/exit", &[("Authorization", &a)], b"");
    m.wait_for("the exit", |m| m.status("m1")["state"] == "stopped");
    let hc = m.status("m1")["hot_cache"].clone();
    assert_eq!(hc["complete"], true, "{hc}");
    assert_eq!(hc["entries"], 2); // one request + 1
    assert!(!m.dir.join("kv/m1.dir-saved").exists());
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.get("/upstream/m1/fake/state").json()["adopted_entries"], 2);
}

#[test]
fn hot_cache_pool_is_pre_faulted_a_big_save_spans_chunks_and_a_replaced_save_goes_back() {
    let m = Mgr::start("[model:m1]\nfake-save-entries = 600\n", "");
    // The initial 8 MiB, pre-faulted in the background.
    m.wait_for("the pool filled", |m| {
        let p = &m.get("/manager/status").json()["manager"]["pool"];
        p["chunks"] == 8 && p["free_faulted"] == 8
    });
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.control("/manager/stop?model=m1").status, 200);
    // 600 entries of 4 KiB + header and index: three 1 MiB chunks.
    let hc = m.status("m1")["hot_cache"].clone();
    assert_eq!((hc["complete"].clone(), hc["entries"].clone(), hc["chunks"].clone()), (json!(true), json!(600), json!(3)), "{hc}");
    let p = m.get("/manager/status").json()["manager"]["pool"].clone();
    assert_eq!(p["held"], 3, "{p}");
    assert_eq!(p["held_by"]["m1"], 3);
    assert!(m.logs().contains("3 chunks handed to the next start"));
    // The next start adopts the three chunks.
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.get("/upstream/m1/fake/state").json()["adopted_entries"], 600);
    // Its own save replaces them: the old three go back to the pool, faulted again.
    assert_eq!(m.control("/manager/stop?model=m1").status, 200);
    let p = m.get("/manager/status").json()["manager"]["pool"].clone();
    assert_eq!(p["held"], 3, "{p}");
    m.wait_for("returned chunks faulted again", |m| {
        let p = &m.get("/manager/status").json()["manager"]["pool"];
        p["free_unfaulted"] == 0 && p["free_faulted"].as_u64().unwrap() >= 2
    });
}

#[test]
fn hot_cache_an_exhausted_pool_sends_the_save_to_the_directory() {
    let m = Mgr::start("[model:m1]\nfake-save-entries = 600\n",
                       "hot-cache-pool-initial-mib = 2\nhot-cache-pool-max-mib = 2\n");
    m.wait_for("the pool filled", |m| m.get("/manager/status").json()["manager"]["pool"]["chunks"] == 2);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.control("/manager/stop?model=m1").status, 200);
    assert!(m.status("m1")["hot_cache"].is_null());
    assert_eq!(std::fs::read_to_string(m.dir.join("kv/m1.dir-saved")).ok().as_deref(), Some("no-room"));
    assert!(m.logs().contains("no room for a save"));
    let p = m.get("/manager/status").json()["manager"]["pool"].clone();
    assert_eq!((p["held"].clone(), p["refused"].clone()), (json!(0), json!(1)), "{p}");
    // hot-cache-cap-mib bounds it too, with room in the pool.
    let m2 = Mgr::start("[model:m1]\nfake-save-entries = 600\n", "hot-cache-cap-mib = 1\n");
    assert_eq!(m2.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m2.control("/manager/stop?model=m1").status, 200);
    assert!(m2.status("m1")["hot_cache"].is_null());
    assert_eq!(std::fs::read_to_string(m2.dir.join("kv/m1.dir-saved")).ok().as_deref(), Some("no-room"));
}

/// Live 2026-11-16 13:12: "hot cache: no room for a save of 3.86 GiB (pool 2.00 GiB free, cap room
/// 12.00 GiB): the worker saves to its directories". Swift's layer copies and host-store segments
/// held 18 of the pool's 20 GiB, the pool could grow to 48 GiB and host RAM had room, but a save
/// took only chunks free at that moment. A save the pool can grow for now goes to the pool; one
/// past host room (or past max, the test above) still goes to the directories.
#[test]
fn hot_cache_a_save_grows_the_pool_when_its_free_chunks_are_short() {
    let dir = std::env::temp_dir().join(format!("rm-savegrow-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avail = dir.join("avail");
    std::fs::write(&avail, (1u64 << 40).to_string()).unwrap();
    // Background growth off (watermark 0): only the save itself can grow the pool.
    let m = Mgr::start_env(
        "[global]\nmem-host-reserve-mib = 16\n[model:m1]\nfake-save-entries = 600\nfake-layer-copy-mib = 7\n",
        "hot-cache-pool-grow-watermark-mib = 0\n",
        &[("RADIANCE_MANAGER_MEMAVAILABLE_FILE", avail.to_str().unwrap())],
    );
    m.wait_for("the pool filled", |m| m.get("/manager/status").json()["manager"]["pool"]["free_faulted"] == 8);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    m.wait_for("layer chunks held", |m| m.status("m1")["layer_copy_chunks"] == 7);
    let p = m.get("/manager/status").json()["manager"]["pool"].clone();
    assert_eq!((p["chunks"].clone(), p["free_faulted"].clone()), (json!(8), json!(1)), "{p}");
    // 600 entries of 4 KiB: three 1 MiB chunks, one free.
    assert_eq!(m.control("/manager/stop?model=m1").status, 200);
    let hc = m.status("m1")["hot_cache"].clone();
    assert_eq!((hc["complete"].clone(), hc["entries"].clone(), hc["chunks"].clone()), (json!(true), json!(600), json!(3)),
               "{hc}\n{}", m.logs());
    assert!(std::fs::read_to_string(m.dir.join("kv/m1.dir-saved")).is_err(), "saved to the directory\n{}", m.logs());
    let p = m.get("/manager/status").json()["manager"]["pool"].clone();
    assert_eq!(p["refused"], 0, "{p}");
    assert!(m.logs().contains("pool: grew by 0.00 GiB to 0.01 GiB for a save by m1"), "{}", m.logs());
    // The next start adopts it; its layer copies take every free chunk again. With host room for
    // one more chunk only, its save (three) cannot be grown for: the directories.
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.get("/upstream/m1/fake/state").json()["adopted_entries"], 600);
    m.wait_for("layer chunks held", |m| m.status("m1")["layer_copy_chunks"] == 7);
    m.wait_for("no free chunk", |m| {
        let p = &m.get("/manager/status").json()["manager"]["pool"];
        p["free_faulted"] == 0 && p["free_unfaulted"] == 0
    });
    std::fs::write(&avail, ((16u64 + 1) << 20).to_string()).unwrap();
    assert_eq!(m.control("/manager/stop?model=m1").status, 200);
    assert_eq!(std::fs::read_to_string(m.dir.join("kv/m1.dir-saved")).ok().as_deref(), Some("no-room"), "{}", m.logs());
    assert_eq!(m.get("/manager/status").json()["manager"]["pool"]["refused"], 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn layer_copies_take_what_the_pool_has_and_go_back_when_the_worker_exits() {
    let m = Mgr::start("[model:m1]\nfake-layer-copy-mib = 3\n", "");
    m.wait_for("the pool filled", |m| m.get("/manager/status").json()["manager"]["pool"]["free_faulted"] == 8);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    m.wait_for("layer chunks held", |m| m.get("/upstream/m1/fake/state").json()["layer_chunks"] == 3);
    assert_eq!(m.status("m1")["layer_copy_chunks"], 3);
    assert_eq!(m.get("/manager/status").json()["manager"]["pool"]["held_by"]["m1:layers"], 3);
    assert!(m.logs().contains("layer copies: 3 chunks"));
    assert_eq!(m.control("/manager/stop?model=m1").status, 200);
    let p = m.get("/manager/status").json()["manager"]["pool"].clone();
    assert!(p["held_by"].get("m1:layers").is_none(), "{p}");
    assert_eq!(m.status("m1")["layer_copy_chunks"], 0);
}

#[test]
fn host_pressure_takes_free_chunks_first_then_layer_copies_then_saved_kv_of_stopped_models() {
    // MemAvailable from a file the test changes; mem-host-reserve-mib 16 comes from [global].
    let dir = std::env::temp_dir().join(format!("rm-avail-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avail = dir.join("avail");
    std::fs::write(&avail, (1u64 << 40).to_string()).unwrap();
    let mib = |n: u64| (n << 20).to_string();
    let m = Mgr::start_env(
        "[global]\nmem-host-reserve-mib = 16\n[model:m1]\nfake-layer-copy-mib = 6\n[model:m2]\n",
        "hot-cache-pool-shrink-below-mib = 4\n",
        &[("RADIANCE_MANAGER_MEMAVAILABLE_FILE", avail.to_str().unwrap())],
    );
    m.wait_for("the pool filled", |m| m.get("/manager/status").json()["manager"]["pool"]["free_faulted"] == 8);
    // m2 saves and stops (its KV held); m1 runs, holding layer copies.
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    assert_eq!(m.control("/manager/stop?model=m2").status, 200);
    assert_eq!(m.status("m2")["hot_cache"]["complete"], true);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    m.wait_for("layer chunks held", |m| m.status("m1")["layer_copy_chunks"] == 6);
    m.wait_for("the pool grew past its initial size", |m| {
        m.get("/manager/status").json()["manager"]["pool"]["chunks"].as_u64().unwrap() > 8
    });
    // Mild: MemAvailable 18 MiB - reserve 16 - shrink-below 4 = -2 MiB. Free chunks go first; the
    // test's MemAvailable does not rise as they go, so the layer copies follow for what is still
    // short; the saved KV stays.
    std::fs::write(&avail, mib(18)).unwrap();
    m.wait_for("the layer copies taken back", |m| m.status("m1")["layer_copy_chunks"] == 0);
    assert_eq!(m.get("/upstream/m1/fake/state").json()["reclaims"], 1);
    // The six layer chunks left the pool; it does not grow back while room is short.
    m.wait_for("the pool at or under its initial size", |m| {
        m.get("/manager/status").json()["manager"]["pool"]["chunks"].as_u64().unwrap() <= 8
    });
    assert_eq!(m.status("m2")["hot_cache"]["complete"], true, "saved KV is not taken under mild pressure");
    // Severe: MemAvailable under the reserve itself. Free chunks below the initial size go, then the
    // saved KV of the stopped model; the running m1 keeps working.
    std::fs::write(&avail, mib(10)).unwrap();
    m.wait_for("the saved KV dropped", |m| m.status("m2")["hot_cache"].is_null());
    let l = m.logs();
    let (a, b, c) = (l.find("free chunks (").unwrap(), l.find("layer copies taken back").unwrap(), l.find("hot cache dropped").unwrap());
    assert!(a < b && b < c, "order: free chunks, layer copies, saved KV\n{l}");
    assert!(l.contains("with no free chunk left"), "{l}");
    assert!(l.contains("below the initial size"));
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn host_grants_share_headroom_and_disconnect_returns_the_reservation() {
    let dir = std::env::temp_dir().join(format!("rm-host-reserve-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avail = dir.join("avail");
    std::fs::write(&avail, (30u64 << 20).to_string()).unwrap();
    let m = Mgr::start_env(
        "[global]\nmem-host-reserve-mib = 16\n[model:m1]\nfake-host-claim-mib = 12\nfake-hold-host-claim = on\n[model:m2]\nfake-host-claim-mib = 11\n[model:m3]\nfake-host-claim-mib = 13\n",
        "hot-cache = off\n",
        &[("RADIANCE_MANAGER_MEMAVAILABLE_FILE", avail.to_str().unwrap())],
    );
    for (model, receipt) in [("m1", "12 MiB answered true"), ("m2", "11 MiB answered false")] {
        assert_eq!(m.post("/v1/chat/completions", json!({"model": model})).status, 200);
        m.wait_for(receipt, |m| m.logs().contains(receipt));
    }
    assert_eq!(m.control("/manager/stop?model=m1").status, 200);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m3"})).status, 200);
    m.wait_for("released host grant", |m| m.logs().contains("13 MiB answered true"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Audit 2026-11-16 §3.4, the live line "pool: 16.00 GiB given back for an engine's host claim of
/// 0.06 GiB": a host claim took the layer copies first and the largest worker's whole set, with
/// free chunks standing by, and Swift's next restore read the file. Room is made from what costs
/// least, and only what is short: a free chunk first; with none, the layer set that fits the
/// shortfall best (the small one, not the largest).
#[test]
fn a_host_claim_takes_a_free_chunk_first_and_else_the_layer_copies_that_fit_best() {
    // MemAvailable 30 MiB, reserve 16, shrink-below 4: room 10 MiB. m1 holds 6 MiB of layer
    // copies and m3 2 MiB: the pool (8 MiB, its most here) has no free chunk left.
    let dir = std::env::temp_dir().join(format!("rm-claim-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avail = dir.join("avail");
    std::fs::write(&avail, (1u64 << 40).to_string()).unwrap();
    let m = Mgr::start_env(
        "[global]\nmem-host-reserve-mib = 16\n[model:m1]\nfake-layer-copy-mib = 6\n[model:m3]\nfake-layer-copy-mib = 2\n\
         [model:m4]\nfake-host-claim-mib = 11\n[model:m2]\nfake-host-claim-mib = 11\n",
        "hot-cache-pool-shrink-below-mib = 4\nhot-cache-pool-max-mib = 8\n",
        &[("RADIANCE_MANAGER_MEMAVAILABLE_FILE", avail.to_str().unwrap())],
    );
    let pool = |m: &Mgr| m.get("/manager/status").json()["manager"]["pool"].clone();
    m.wait_for("the pool filled", |m| pool(m)["free_faulted"] == 8);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    m.wait_for("m1's layer chunks", |m| m.status("m1")["layer_copy_chunks"] == 6);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m3"})).status, 200);
    m.wait_for("m3's layer chunks", |m| m.status("m3")["layer_copy_chunks"] == 2);
    assert_eq!(pool(&m)["free_faulted"].as_u64().unwrap() + pool(&m)["free_unfaulted"].as_u64().unwrap(), 0);
    std::fs::write(&avail, (30u64 << 20).to_string()).unwrap();
    // 1. No free chunk: a claim 1 MiB over the room takes the set that fits, m3's 2 MiB.
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m4"})).status, 200);
    m.wait_for("the first claim answered", |m| m.logs().contains("host claim of 11 MiB answered true"));
    assert_eq!(m.status("m3")["layer_copy_chunks"], 0, "{}", m.logs());
    assert_eq!(m.status("m1")["layer_copy_chunks"], 6, "the largest set went for a 1 MiB shortfall:\n{}", m.logs());
    // 2. The pool has grown a free chunk back (it may: room is 10 MiB): the next claim takes that,
    // and m1's copies stay.
    m.wait_for("a free chunk again", |m| pool(m)["free_faulted"].as_u64().unwrap() >= 1);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    m.wait_for("the second claim answered", |m| m.logs().matches("host claim of 11 MiB answered true").count() == 2);
    assert_eq!(m.status("m1")["layer_copy_chunks"], 6, "layer copies taken while a free chunk stood by:\n{}", m.logs());
    assert!(m.logs().contains("given back for an engine's host claim"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_manager_arbitrates_a_claim_with_park_orders() {
    // A fake card of 32 GiB with 30 used: m1 holds 20 GiB of idle KV (pushed as extents); m2 claims
    // 8 GiB. The manager plans rung 1 on m1, orders the park, sees the
    // card's free memory rise, and grants.
    let dir = std::env::temp_dir().join(format!("rm-arb-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("mem_info_vram_total"), (32u64 << 30).to_string()).unwrap();
    std::fs::write(dir.join("mem_info_vram_used"), (30u64 << 30).to_string()).unwrap();
    let d = dir.to_str().unwrap();
    let m = Mgr::start(&format!(
        "[global]\nmem-device = {d}\n[model:m1]\nfake-vram-gib = 20\n[model:m2]\nfake-claim-gib = 8\n"
    ), "mem-credit-wait-extra-ms = 500\n");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    m.wait_for("m1's extents", |m| m.logs().contains("[m1]") );
    std::thread::sleep(std::time::Duration::from_millis(300));
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    m.wait_for("the claim answered", |m| m.logs().contains("claim answered:"));
    let logs = m.logs();
    assert!(logs.contains("claim answered: GRANT"), "{logs}");
    assert!(logs.contains("park order"), "{logs}");
    let used: u64 = std::fs::read_to_string(dir.join("mem_info_vram_used")).unwrap().trim().parse().unwrap();
    assert!(used <= 24u64 << 30, "used {used}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_claim_larger_than_the_card_is_refused_by_the_manager() {
    let dir = std::env::temp_dir().join(format!("rm-arb2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("mem_info_vram_total"), (32u64 << 30).to_string()).unwrap();
    std::fs::write(dir.join("mem_info_vram_used"), (1u64 << 30).to_string()).unwrap();
    let d = dir.to_str().unwrap();
    let m = Mgr::start(&format!("[global]\nmem-device = {d}\n[model:m2]\nfake-claim-gib = 40\n"), "");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    m.wait_for("the claim answered", |m| m.logs().contains("claim answered:"));
    assert!(m.logs().contains("claim answered: REFUSE"), "{}", m.logs());
    assert_eq!(m.get("/manager/status").json()["manager"]["arbiter"]["refused"], 1);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn hot_cache_a_save_sent_to_the_directory_drops_the_older_hot_cache_save() {
    // Two 1 MiB chunks: m1's first save takes one; m2's layer copies take the other; m1's next save
    // finds no room and goes to the directory, so the older save in the pool must not be handed to
    // m1's next start nor persisted (its worker had adopted it and given pages back).
    let m = Mgr::start("[model:m1]\n[model:m2]\nfake-layer-copy-mib = 1\n",
                       "hot-cache-pool-initial-mib = 2\nhot-cache-pool-max-mib = 2\n");
    m.wait_for("the pool filled", |m| m.get("/manager/status").json()["manager"]["pool"]["chunks"] == 2);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.control("/manager/stop?model=m1").status, 200);
    assert_eq!(m.status("m1")["hot_cache"]["entries"], 2);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    m.wait_for("m2's layer chunk", |m| m.status("m2")["layer_copy_chunks"] == 1);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.get("/upstream/m1/fake/state").json()["adopted_entries"], 2);
    assert_eq!(m.control("/manager/stop?model=m1").status, 200);
    assert_eq!(std::fs::read_to_string(m.dir.join("kv/m1.dir-saved")).ok().as_deref(), Some("no-room"));
    assert!(m.status("m1")["hot_cache"].is_null(), "{}", m.status("m1"));
    assert!(m.logs().contains("the older hot-cache save is dropped"));
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    assert_eq!(m.get("/upstream/m1/fake/state").json()["adopted_entries"], 0);
}

fn fake_card(tag: &str, total_gib: u64, used_gib: u64) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rm-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("mem_info_vram_total"), (total_gib << 30).to_string()).unwrap();
    std::fs::write(dir.join("mem_info_vram_used"), (used_gib << 30).to_string()).unwrap();
    dir
}

#[test]
fn a_claim_short_of_an_active_engine_makes_it_yield_then_parks_it() {
    // m1 holds 20 GiB of idle KV but is serving a 1.5 s request: the plan over idle engines needs
    // it, so it yields (new requests held), and once the request finishes the park order follows.
    let dir = fake_card("yield", 32, 30);
    let m = Mgr::start(&format!(
        "[global]\nmem-device = {}\n[model:m1]\nfake-vram-gib = 20\nfake-vram-class = weights\n[model:m2]\nfake-claim-gib = 8\n",
        dir.display()), "mem-credit-wait-extra-ms = 500\n");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    std::thread::sleep(std::time::Duration::from_millis(300));
    std::thread::scope(|s| {
        let slow = s.spawn(|| m.post("/v1/chat/completions", json!({"model": "m1", "fake_delay_ms": 1500})).status);
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
        m.wait_for("m1 yielding", |m| m.logs().contains("[manager] yielding: claim"));
        assert_eq!(slow.join().unwrap(), 200);
    });
    m.wait_for("the claim answered", |m| m.logs().contains("claim answered:"));
    let logs = m.logs();
    assert!(logs.contains("claim answered: GRANT"), "{logs}");
    assert!(logs.contains("park order"), "{logs}");
    assert!(logs.contains("yielding ended: claim"), "{logs}");
    assert!(m.status("m1")["yielding"].is_null());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_yield_that_would_lose_waiting_requests_ends_and_the_claim_times_out() {
    let dir = fake_card("yield2", 32, 30);
    let m = Mgr::start(&format!(
        "[global]\nmem-device = {}\n[model:m1]\nmax-queued-requests = 4\nfake-vram-gib = 20\nfake-vram-class = weights\n[model:m2]\nmem-claim-timeout = 3\nfake-claim-gib = 8\n",
        dir.display()), "");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    std::thread::sleep(std::time::Duration::from_millis(300));
    std::thread::scope(|s| {
        let slow = s.spawn(|| m.post("/v1/chat/completions", json!({"model": "m1", "fake_delay_ms": 1000})).status);
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
        m.wait_for("m1 yielding", |m| m.logs().contains("[manager] yielding: claim"));
        // Held while m1 yields; served once the yield ends.
        // (It outlasts the claim's 3 s timeout once released: m1 stays active and the claim is refused.)
        let held = s.spawn(|| m.post("/v1/chat/completions", json!({"model": "m1", "fake_delay_ms": 4000})).status);
        m.wait_for("held", |m| m.status("m1")["held"] == 1);
        assert_eq!(slow.join().unwrap(), 200);
        assert_eq!(held.join().unwrap(), 200);
    });
    m.wait_for("the claim answered", |m| m.logs().contains("claim answered:"));
    let logs = m.logs();
    assert!(logs.contains("requests arrived while it drained"), "{logs}");
    assert!(logs.contains("claim answered: REFUSE"), "{logs}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_workers_own_uncommitted_grant_does_not_hold_up_its_next_claim() {
    // An engine's startup claim stays uncommitted (no DONE) through its KV carve's claim: the
    // second claim must not count the first (it waited for the manager to forget it, 60 s).
    let dir = fake_card("own", 32, 4);
    let m = Mgr::start(&format!(
        "[global]\nmem-device = {}\n[model:m2]\nfake-claim-gib = 16\nfake-claim-twice = on\n",
        dir.display()), "");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    m.wait_for("both claims answered", |m| m.logs().matches("claim answered: GRANT").count() == 2);
    assert!(!m.logs().contains("granted in 1"), "{}", m.logs());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn host_store_chunks_come_from_the_pool_go_back_with_give_and_on_reclaim() {
    let dir = std::env::temp_dir().join(format!("rm-store-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let avail = dir.join("avail");
    std::fs::write(&avail, (1u64 << 40).to_string()).unwrap();
    let m = Mgr::start_env("[global]\nmem-host-reserve-mib = 16\n[model:m1]\nfake-store-mib = 3\n",
                           "hot-cache-pool-shrink-below-mib = 4\n",
                           &[("RADIANCE_MANAGER_MEMAVAILABLE_FILE", avail.to_str().unwrap())]);
    m.wait_for("the pool filled", |m| m.get("/manager/status").json()["manager"]["pool"]["free_faulted"] == 8);
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m1"})).status, 200);
    m.wait_for("3 store chunks held", |m| m.logs().contains("holding 3 store chunks"));
    // One handed back with GIVE: the manager knows it by inode and releases it.
    m.wait_for("one given back", |m| m.status("m1")["store_chunks"] == 2);
    assert!(!m.logs().contains("are not its chunks"), "{}", m.logs());
    // Host pressure: RECLAIM store takes the rest back (after layer copies, of which there are none).
    std::fs::write(&avail, (18u64 << 20).to_string()).unwrap();
    m.wait_for("store reclaimed", |m| m.status("m1")["store_chunks"] == 0);
    assert!(m.logs().contains("host-store segments given back"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn back_to_back_runtime_claims_do_not_both_count_on_the_same_free_memory() {
    // 28 GiB free: 8 GiB is granted; 24 GiB more would fit only if the first grant were already
    // committed. The fake commits nothing, so the second waits on the first's 8 GiB and, with
    // nothing to park, is refused at its 3 s timeout (both granted overcommitted krea2's card).
    let dir = fake_card("b2b", 32, 4);
    let m = Mgr::start(&format!(
        "[global]\nmem-device = {}\n[model:m2]\nmem-claim-timeout = 3\nfake-claims = 8,24\n",
        dir.display()), "");
    assert_eq!(m.post("/v1/chat/completions", json!({"model": "m2"})).status, 200);
    m.wait_for("both answered", |m| m.logs().matches("claim answered:").count() == 2);
    let logs = m.logs();
    // The two claims are sent back to back and each is arbitrated on a thread of its own, so
    // either may reach the arbiter first (about one run in six it is the second). What must hold
    // is that exactly one is granted: 8 then 24 does not fit, and neither does 24 then 8.
    let answers: Vec<&str> = logs.lines().filter(|l| l.contains("claim answered:")).collect();
    let granted = answers.iter().filter(|l| l.contains("claim answered: GRANT")).count();
    let refused = answers.iter().filter(|l| l.contains("claim answered: REFUSE")).count();
    assert_eq!((granted, refused), (1, 1), "{logs}");
    assert!(answers.iter().any(|l| l.contains("-r0 ")) && answers.iter().any(|l| l.contains("-r1 ")), "{logs}");
    std::fs::remove_dir_all(&dir).unwrap();
}

fn mcp_post(m:&Mgr, v:Value)->Resp {
    m.req("POST","/mcp",&[("Authorization",&format!("Bearer {KEY}")),("Content-Type","application/json"),("Accept","application/json, text/event-stream")],v.to_string().as_bytes())
}
/// MCP_MODELS' routes file (mcp.toml): an alias of the canvas.
const MCP_ROUTES:&str="[canvas-edit]\nmodel = \"canvas\"\n";
const MCP_MODELS:&str="[model:canvas]\nuse = image\n[manager:canvas]\ncapabilities-in = text,image\ncapabilities-out = image\ndescription = Test canvas\n[model:words]\nuse = text\n[model:krea2]\n[model:m1]\n";
#[test]
fn mcp_transport_auth_catalog_and_direct_call_errors() {
    let m=Mgr::start(MCP_MODELS,"routes = mcp.toml\nmcp-public-url = http://localhost:8000\nmcp-default-image = canvas\nmcp-default-edit = canvas\n");
    assert_eq!(m.req("POST","/mcp",&[],b"{}").status,401);
    assert_eq!(m.get("/mcp").status,405);
    assert_eq!(m.req("POST","/mcp",&[("Origin","http://evil.test")],b"{}").status,403);
    assert_eq!(m.req("OPTIONS","/mcp",&[("Origin","http://evil.test")],b"").status,403);
    let init=mcp_post(&m,json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","clientInfo":{"name":"test","version":"1"},"capabilities":{}}}));
    assert_eq!(init.status,200);assert_eq!(init.json()["result"]["serverInfo"]["name"],"radiance");
    let notification=mcp_post(&m,json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
    assert_eq!(notification.status,202);assert!(notification.body.is_empty());
    let tools=mcp_post(&m,json!({"jsonrpc":"2.0","id":"tools","method":"tools/list"})).json();
    let choices=&tools["result"]["tools"][0]["inputSchema"]["properties"]["model"]["enum"];
    assert_eq!(choices,&json!(["canvas","canvas-edit"]));
    let wrong=mcp_post(&m,json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"generate_image","arguments":{"prompt":"a cat","model":"old-comfy-name"}}})).json();
    assert_eq!(wrong["result"]["isError"],true);assert!(wrong["result"]["structuredContent"]["error"].as_str().unwrap().contains("canvas, canvas-edit"));
    assert_eq!(m.status("canvas")["state"],"stopped");
    assert_eq!(mcp_post(&m,json!({"jsonrpc":"2.0","id":3,"method":"bogus"})).json()["error"]["code"],-32601);
    assert_eq!(mcp_post(&m,json!([])).status,400);
    let invalid=m.req("POST","/mcp",&[("Authorization",&format!("Bearer {KEY}")),("Content-Type","application/json"),("MCP-Protocol-Version","invalid")],b"{}");
    assert_eq!(invalid.status,400);
}

#[test]
fn litellm_mcp_rest_discovers_and_calls_the_native_tools() {
    let m = Mgr::start(MCP_MODELS, "mcp-public-url = http://localhost:8000\n");
    assert_eq!(m.req("GET", "/v1/mcp/server", &[], b"").status, 401);
    let servers = m.get("/v1/v1/mcp/server").json();
    assert_eq!(servers, m.get("/v1/mcp/server").json());
    assert_eq!(servers[0]["server_id"], "radiance-image");
    let tools = m.get("/v1/mcp-rest/tools/list?server_id=radiance-image").json();
    let native = mcp_post(&m, json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})).json();
    assert_eq!(tools, native["result"]);
    assert_eq!(m.get("/mcp-rest/tools/list?server_id=unknown").status, 404);
    assert_eq!(m.post("/mcp-rest/tools/call", json!({"name": "upload_image"})).status, 400);
    let ticket = m.post("/v1/mcp-rest/tools/call", json!({
        "server_id": "radiance-image", "name": "upload_image", "arguments": {},
    })).json();
    assert_eq!(ticket["isError"], false);
    assert!(ticket["structuredContent"]["upload_url"].as_str().unwrap().contains("/mcp/uploads/"));
    let disabled = Mgr::start(MCP_MODELS, "mcp = off\n");
    assert_eq!(disabled.get("/v1/mcp/server").json(), json!([]));
    assert_eq!(disabled.get("/mcp-rest/tools/list").status, 404);
}

#[test]
fn mcp_upload_generation_edit_and_presets_use_normal_worker_dispatch() {
    let m=Mgr::start(MCP_MODELS,"routes = mcp.toml\nmcp-public-url = http://localhost:8000\nmcp-default-image = render\nmcp-default-edit = revise\n");
    std::fs::write(m.dir.join("mcp.toml"),format!("{MCP_ROUTES}[render]\nmodel = \"canvas\"\nset = {{ fake_mcp_image = true, steps = 7 }}\n[revise]\nmodel = \"canvas\"\nset = {{ fake_mcp_image = true, mode = \"identity_edit\" }}\n")).unwrap();
    assert_eq!(m.control("/manager/reload").status,200);
    // No information tool call or even initialize is needed before the operation.
    let generated=mcp_post(&m,json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"generate_image","arguments":{"prompt":"a cat","seed":0,"request_id":"direct"}}})).json();
    let result=&generated["result"]["structuredContent"];
    assert_eq!(result["status"],"completed","{generated}");
    let from_rest = m.post("/mcp-rest/tools/call", json!({
        "server_id": "radiance-image", "name": "generate_image",
        "arguments": {"prompt": "a cat", "seed": 0, "request_id": "direct"},
    }));
    assert_eq!(from_rest.status, 200);
    assert_eq!(from_rest.json()["structuredContent"], *result);
    assert_eq!(result["result"]["request"]["model"],"canvas");assert_eq!(result["result"]["request"]["steps"],7);assert_eq!(result["result"]["request"]["seed"],0);
    let image=result["result"]["images"][0]["image"].as_str().unwrap();
    let download=m.req("GET",&format!("/mcp/media/{image}"),&[],b"");assert_eq!(download.status,200);assert!(download.body.starts_with(b"\x89PNG"));
    let ticket=mcp_post(&m,json!({"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"upload_image","arguments":{}}})).json();
    let url=ticket["result"]["structuredContent"]["upload_url"].as_str().unwrap();let path=url.strip_prefix("http://localhost:8000").unwrap();
    let upload=m.req("PUT",path,&[],b"\x89PNG\r\n\x1a\ninput");assert_eq!(upload.status,200);
    let reference=upload.json()["image"].clone();
    let edited=mcp_post(&m,json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"edit_image","arguments":{"prompt":"combine","image":[image,reference]}}})).json();
    let result=&edited["result"]["structuredContent"];
    assert_eq!(result["status"],"completed","{edited}");assert_eq!(result["result"]["request"]["mode"],"identity_edit");
    assert_eq!(result["result"]["request"]["images"].as_array().unwrap().len(),2);
    assert_eq!(m.req("PUT","/mcp/uploads/not-a-ticket",&[],b"test").status,401);
    assert_eq!(m.req("GET","/mcp/media/../../etc/passwd",&[],b"").status,401);
    // Reload changes the next tools/list: no separate catalog file, restart or stale snapshot.
    let conf=m.dir.join("mcp.toml");let text=std::fs::read_to_string(&conf).unwrap().replace("canvas-edit","renamed-edit");std::fs::write(conf,text).unwrap();
    assert_eq!(m.control("/manager/reload").status,200);
    let tools=mcp_post(&m,json!({"jsonrpc":"2.0","id":4,"method":"tools/list"})).json();
    assert!(tools.to_string().contains("renamed-edit"));assert!(!tools.to_string().contains("canvas-edit"));
}


#[test]
fn a_starting_workers_claim_can_park_a_peer_waiting_for_pre_admission_memory() {
    // Both registry orders and three memory shortfalls. Wait for observable claim admission,
    // never a guessed sleep, before starting the second worker.
    for (existing,starting) in [("m1","m2"),("m2","m1")] { for claim in [6,8,10] {
        let dir=fake_card(&format!("admission-cycle-{existing}-{claim}"),32,28);
        let m=Mgr::start(&format!("[global]\nmem-device = {}\n[model:{existing}]\nmem-claim-timeout = 3\nfake-vram-gib = 12\nfake-vram-class = weights\n[model:{starting}]\nmem-claim-timeout = 3\nfake-vram-gib = 12\nfake-vram-class = weights\nfake-claim-gib = {claim}\nfake-ready-after-claim = on\n",dir.display()),"hold-timeout-s = 6\n");
        assert_eq!(m.post("/v1/chat/completions",json!({"model":existing})).status,200);
        std::thread::scope(|s| {
            let admission=s.spawn(|| m.post("/v1/chat/completions",json!({"model":existing,"fake_admission_claim_gib":claim})).status);
            m.wait_for("first claim queued",|m|m.logs().contains("pre-admission allocation"));
            let startup=s.spawn(||m.post("/v1/chat/completions",json!({"model":starting})).status);
            assert_eq!(startup.join().unwrap(),200,"{}",m.logs());
            assert_eq!(admission.join().unwrap(),200,"{}",m.logs());
        });
        let logs=m.logs();
        assert!(logs.contains("steps aside"),"{logs}");
        assert!(!logs.contains("claim answered: REFUSE"),"{logs}");
        assert!(!logs.contains("exited (code"),"pending requests must survive: {logs}");
        assert_eq!(m.status(existing)["state"],"ready");assert_eq!(m.status(starting)["state"],"ready");
        assert_eq!(m.status(existing)["in_flight"],0);assert_eq!(m.status(starting)["held"],0);
        m.wait_for("no claims left",|m|m.get("/manager/status").json()["manager"]["arbiter"]["arbitrating"]==0);
        std::fs::remove_dir_all(&dir).unwrap();
    }}
}


#[test]
fn memory_claims_do_not_make_busy_or_unreported_workers_safe_to_park() {
    for (label,opts,busy) in [("busy","",true),("unreported","fake-report-fail = on\n",false)] {
        let dir=fake_card(&format!("admission-{label}"),32,28);
        let m=Mgr::start(&format!("[global]\nmem-device = {}\n[model:m1]\nmem-claim-timeout = 3\nfake-vram-gib = 12\nfake-vram-class = weights\n{opts}[model:m2]\nmem-claim-timeout = 3\nfake-vram-gib = 12\nfake-vram-class = weights\nfake-claim-gib = 8\nfake-ready-after-claim = on\n",dir.display()),"hold-timeout-s = 6\n");
        assert_eq!(m.post("/v1/chat/completions",json!({"model":"m1"})).status,200);
        std::thread::scope(|s| {
            let admission=s.spawn(||m.post("/v1/chat/completions",json!({"model":"m1","fake_admission_claim_gib":8,"fake_admission_busy":busy})).status);
            m.wait_for("claim queued",|m|m.logs().contains("pre-admission allocation"));
            let startup=s.spawn(||m.post("/v1/chat/completions",json!({"model":"m2"})).status);
            assert_eq!(admission.join().unwrap(),503,"{}",m.logs());
            // Busy may drain after its claim is refused, then park. Missing reports never become safe.
            let result=startup.join().unwrap();
            assert!(if busy {result==200 || result==503} else {result==503},"{}",m.logs());
        });
        let logs=m.logs();
        assert!(!logs.contains("busy park attempted"),"{logs}");
        if !busy {assert!(!logs.contains("I fake: park order"),"{logs}");}
        assert!(!logs.contains("exited (code"),"{logs}");
        m.wait_for("all claims answered",|m|m.get("/manager/status").json()["manager"]["arbiter"]["arbitrating"]==0);
        assert_eq!(m.status("m1")["in_flight"],0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn crashed_pre_admission_claimant_does_not_strand_a_starting_workers_claim() {
    let dir=fake_card("admission-crash",32,28);
    let m=Mgr::start(&format!("[global]\nmem-device = {}\n[model:m1]\nmem-claim-timeout = 10\nfake-vram-gib = 12\nfake-vram-class = weights\n[model:m2]\nmem-claim-timeout = 10\nfake-vram-gib = 12\nfake-vram-class = weights\nfake-claim-gib = 8\nfake-ready-after-claim = on\n",dir.display()),"hold-timeout-s = 8\n");
    assert_eq!(m.post("/v1/chat/completions",json!({"model":"m1"})).status,200);
    let pid=m.status("m1")["pid"].as_i64().unwrap() as i32;
    std::thread::scope(|s| {
        let admission=s.spawn(||m.post("/v1/chat/completions",json!({"model":"m1","fake_admission_claim_gib":8,"fake_admission_busy":true})).status);
        m.wait_for("first claim queued",|m|m.logs().contains("pre-admission allocation"));
        let startup=s.spawn(||m.post("/v1/chat/completions",json!({"model":"m2"})).status);
        m.wait_for("starting worker has a claim",|m|m.logs().contains("GiB (fake claim)"));
        unsafe {libc::kill(pid,libc::SIGKILL);}
        // Simulate the card freeing the crashed process's allocations.
        std::fs::write(dir.join("mem_info_vram_used"),(16u64<<30).to_string()).unwrap();
        assert!(admission.join().unwrap()>=500);
        assert_eq!(startup.join().unwrap(),200,"{}",m.logs());
    });
    m.wait_for("no arbitration stranded",|m|m.get("/manager/status").json()["manager"]["arbiter"]["arbitrating"]==0);
    assert!(m.status("m2")["yielding"].is_null());
    assert_eq!(m.status("m2")["in_flight"],0);
    std::fs::remove_dir_all(&dir).unwrap();
}


#[test]
fn stale_or_zero_park_replies_never_earn_unmeasured_memory_credit() {
    for (label,opts,success) in [("stale","fake-stale-park-once = on\n",true),("zero","fake-park-noop = on\n",false)] {
        let dir=fake_card(&format!("admission-{label}"),32,28);
        let m=Mgr::start(&format!("[global]\nmem-device = {}\n[model:m1]\nmem-claim-timeout = 3\nfake-vram-gib = 12\nfake-vram-class = weights\n{opts}[model:m2]\nmem-claim-timeout = 3\nfake-vram-gib = 12\nfake-vram-class = weights\nfake-claim-gib = 8\nfake-ready-after-claim = on\n",dir.display()),"hold-timeout-s = 6\n");
        assert_eq!(m.post("/v1/chat/completions",json!({"model":"m1"})).status,200);
        std::thread::scope(|s| {
            let admission=s.spawn(||m.post("/v1/chat/completions",json!({"model":"m1","fake_admission_claim_gib":8})).status);
            m.wait_for("first claim queued",|m|m.logs().contains("pre-admission allocation"));
            let startup=s.spawn(||m.post("/v1/chat/completions",json!({"model":"m2"})).status);
            let a=admission.join().unwrap();let b=startup.join().unwrap();
            assert_eq!((a,b),if success {(200,200)} else {(503,503)},"{}",m.logs());
        });
        let logs=m.logs();
        if success {
            assert!(logs.contains("stale park rejected without freeing memory"),"{logs}");
            assert!(logs.contains("an older report (409), re-planned"),"{logs}");
            assert!(!logs.contains("claim answered: REFUSE"),"{logs}");
        } else {
            assert!(logs.contains("park returned zero without freeing memory"),"{logs}");
            assert!(!logs.contains("claim answered: GRANT"),"{logs}");
            assert_eq!(std::fs::read_to_string(dir.join("mem_info_vram_used")).unwrap().trim(),(28u64<<30).to_string());
        }
        m.wait_for("no pending arbitration",|m|m.get("/manager/status").json()["manager"]["arbiter"]["arbitrating"]==0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn disconnected_pre_admission_request_does_not_strand_peer_claims_or_http_leases() {
    let dir=fake_card("admission-disconnect",32,28);
    let m=Mgr::start(&format!("[global]\nmem-device = {}\n[model:m1]\nmem-claim-timeout = 3\nfake-vram-gib = 12\nfake-vram-class = weights\n[model:m2]\nmem-claim-timeout = 3\nfake-vram-gib = 12\nfake-vram-class = weights\nfake-claim-gib = 8\nfake-ready-after-claim = on\n",dir.display()),"hold-timeout-s = 6\n");
    assert_eq!(m.post("/v1/chat/completions",json!({"model":"m1"})).status,200);
    let body=json!({"model":"m1","fake_admission_claim_gib":8}).to_string();
    let mut client=TcpStream::connect(("127.0.0.1",m.port)).unwrap();
    write!(client,"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {KEY}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
    m.wait_for("admission claim queued",|m|m.logs().contains("pre-admission allocation"));
    drop(client);
    assert_eq!(m.post("/v1/chat/completions",json!({"model":"m2"})).status,200,"{}",m.logs());
    m.wait_for("HTTP lease released",|m|m.status("m1")["in_flight"]==0);
    m.wait_for("claims settled",|m|m.get("/manager/status").json()["manager"]["arbiter"]["arbitrating"]==0);
    assert!(m.status("m1")["yielding"].is_null());
    assert!(m.status("m2")["yielding"].is_null());
    assert_eq!(m.status("m2")["held"],0);
    std::fs::remove_dir_all(&dir).unwrap();
}

fn open_inference(m: &Mgr, body: Value) -> TcpStream {
    let body = body.to_string();
    let mut s = TcpStream::connect(("127.0.0.1", m.port)).unwrap();
    write!(s,"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {KEY}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
    s
}
fn cancellation_scenario(claims: usize, shared: bool) {
    let dir = fake_card(if shared {"cancel-shared"} else if claims==2 {"cancel-queued"} else {"cancel-wait"},32,30);
    let m = Mgr::start(&format!("[global]\nmax-queued-requests = 8\nmem-device = {}\n[model:m1]\nmem-claim-timeout = 30\nfake-vram-gib = 0\nfake-vram-class = weights\n[model:m2]\nfake-vram-gib = 28\nfake-vram-class = weights\n",dir.display()),"mem-yield-after-ms = 10\n");
    assert_eq!(m.post("/v1/chat/completions",json!({"model":"m1"})).status,200);
    assert_eq!(m.post("/v1/chat/completions",json!({"model":"m2"})).status,200);
    let victim = open_inference(&m,json!({"model":"m2","stream":true,"fake_chunks":1000,"fake_delay_ms":100}));
    m.wait_for("victim busy",|m|m.get("/upstream/m2/fake/state").json()["in_flight"]==1);
    let keep = shared.then(||open_inference(&m,json!({"model":"m1","stream":true,"fake_chunks":1000,"fake_delay_ms":100})));
    if shared { m.wait_for("shared demand",|m|m.get("/upstream/m1/fake/state").json()["in_flight"]==1); }
    let clients: Vec<_> = (0..claims).map(|_|open_inference(&m,json!({"model":"m1","fake_admission_claim_gib":8,"fake_request_claim":true}))).collect();
    m.wait_for("all request claims queued",|m|m.logs().matches("queued: 8.00 GiB (pre-admission allocation)").count()==claims);
    drop(clients);
    if shared {
        m.wait_for("one surviving HTTP request",|m|m.status("m1")["in_flight"]==1);
        assert!(m.get("/manager/status").json()["manager"]["arbiter"]["arbitrating"].as_i64().unwrap()>0);
        // The surviving request still needs this model; releasing the peer lets its shared claim finish.
        drop(victim);
        m.wait_for("shared claim granted",|m|m.logs().contains("claim answered: GRANT admission-"));
        assert!(!m.logs().contains("request_cancelled"),"{}",m.logs());
        drop(keep);
    } else {
        let until = Instant::now()+Duration::from_secs(2);
        loop {
            let s=m.get("/manager/status").json();
            if m.status("m1")["in_flight"]==0 && s["manager"]["arbiter"]["arbitrating"]==0 {break;}
            assert!(Instant::now()<until,"cancelled claims did not stop promptly: {}",m.logs());
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(m.get("/manager/status").json()["manager"]["arbiter"]["committing"],0);
        assert!(m.logs().contains("request_cancelled"),"{}",m.logs());
        assert_eq!(m.get("/upstream/m2/fake/state").json()["in_flight"],1);
        assert!(m.status("m2")["yielding"].is_null());
        assert!(!m.logs().contains("claim answered: GRANT admission-"),"{}",m.logs());
        drop(victim);
    }
    m.wait_for("no abandoned HTTP leases",|m|m.status("m1")["in_flight"]==0 && m.status("m2")["in_flight"]==0);
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn disconnected_request_cancels_its_memory_wait_before_the_peer_finishes() { cancellation_scenario(1,false); }
#[test]
fn disconnected_requests_cancel_claims_queued_behind_another_claim() { cancellation_scenario(2,false); }
#[test]
fn disconnect_keeps_a_shared_restore_claim_for_the_remaining_request() { cancellation_scenario(1,true); }
