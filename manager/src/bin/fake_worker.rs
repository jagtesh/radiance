//! radiance-fake-worker: the worker side of the manager contract without a GPU, for the
//! manager's integration tests (manager/tests/e2e.rs). It answers the handshake and
//! `--print-config` from its `[model:NAME]` section, serves a few OpenAI-shaped routes, notices
//! cancellations, adopts a hot cache from descriptor 3 and saves one into descriptor 4 at SIGTERM.
//!
//! Knobs, as keys of its [model:NAME] section: fake-start-ms (delay before it listens),
//! fake-fail-start = on (exits 1 at start), bad-option (refused by --print-config, as an unknown
//! engine option is), max-num-seqs, max-queued-requests, max-waiting-requests, mem-kv-save-dir.
//! FAKE_PROTOCOL in the environment overrides the protocol version it answers.

use bytes::Bytes;
use http_body_util::{combinators::UnsyncBoxBody, BodyExt, Full};
use hyper::body::{Body, Frame, Incoming};
use hyper::{Request, Response};
use radiance_manager::config::parse_ini;
use radiance_manager::kvsave;
use radiance_manager::manager::Gone;
use radiance_manager::protocol::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::os::fd::AsRawFd;
use std::pin::Pin;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

type RB = UnsyncBoxBody<Bytes, Infallible>;

struct St {
    served: String,
    adopted: AtomicI64,
    cancelled: AtomicI64,
    requests: AtomicI64,
    in_flight: AtomicI64,
    save_fd: i32,
}

fn full(v: Value) -> Response<RB> {
    let mut r = Response::new(Full::new(Bytes::from(v.to_string())).boxed_unsync());
    r.headers_mut().insert("content-type", "application/json".parse().unwrap());
    r
}

/// A stream that counts itself cancelled when dropped before its end.
struct Sse {
    st: Arc<St>,
    left: i64,
    delay: Duration,
    sleep: Option<Pin<Box<tokio::time::Sleep>>>,
    done: bool,
    model: String,
}

impl Drop for Sse {
    fn drop(&mut self) {
        if !self.done {
            self.st.cancelled.fetch_add(1, Ordering::SeqCst);
        }
        self.st.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Body for Sse {
    type Data = Bytes;
    type Error = Infallible;
    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        if self.done {
            return Poll::Ready(None);
        }
        if self.sleep.is_none() {
            let d = self.delay;
            self.sleep = Some(Box::pin(tokio::time::sleep(d)));
        }
        match self.sleep.as_mut().unwrap().as_mut().poll(cx) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(()) => self.sleep = None,
        }
        if self.left == 0 {
            self.done = true;
            return Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(b"data: [DONE]\n\n")))));
        }
        self.left -= 1;
        let chunk = json!({"object": "chat.completion.chunk", "model": self.model, "choices": [{"delta": {"content": format!("t{} ", self.left)}}]});
        Poll::Ready(Some(Ok(Frame::data(Bytes::from(format!("data: {chunk}\n\n"))))))
    }
}

use std::future::Future;

/// The engine's check (core/engine_mem.cpp manager_alive): the stop byte, or an answer to ASK.
fn manager_alive(parent: i32) -> bool {
    if unsafe { libc::getppid() } != parent {
        return false;
    }
    let fd = FD_CONTROL;
    if unsafe { libc::send(fd, ASK_BYTE.as_ptr() as *const libc::c_void, 1, libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL) } != 1 {
        return false;
    }
    let until = std::time::Instant::now() + Duration::from_secs(1);
    while std::time::Instant::now() < until {
        let mut p = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
        let ms = until.saturating_duration_since(std::time::Instant::now()).as_millis() as i32 + 1;
        if unsafe { libc::poll(&mut p, 1, ms) } <= 0 {
            return false;
        }
        let mut buf = [0u8; 64];
        let n = unsafe { libc::recv(fd, buf.as_mut_ptr() as *mut libc::c_void, 64, libc::MSG_DONTWAIT) };
        if n <= 0 {
            return false;
        }
        if buf[..n as usize].iter().any(|&b| b == STOP_BYTE.as_bytes()[0] || b == ALIVE_BYTE.as_bytes()[0]) {
            return true;
        }
    }
    false
}

async fn handle(st: Arc<St>, req: Request<Incoming>, gone: Arc<Gone>) -> Response<RB> {
    let path = req.uri().path().to_string();
    let ct = req.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let xff = req.headers().get("x-forwarded-for").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let body = req.into_body().collect().await.map(|b| b.to_bytes()).unwrap_or_default();
    match path.as_str() {
        "/health" => full(json!({"status": "ok"})),
        "/server_info" => full(json!({"model": st.served})),
        "/fake/state" => full(json!({
            "served": st.served, "pid": std::process::id(),
            "adopted_entries": st.adopted.load(Ordering::SeqCst),
            "cancelled": st.cancelled.load(Ordering::SeqCst),
            "requests": st.requests.load(Ordering::SeqCst),
            "in_flight": st.in_flight.load(Ordering::SeqCst),
        })),
        "/fake/crash" => std::process::exit(3),
        // Leaves on its own, as an exit order from the memory board does (rung 4): no STOP byte.
        "/fake/exit" => {
            unsafe { libc::kill(libc::getpid(), libc::SIGTERM) };
            full(json!({"exiting": true}))
        }
        p if p.starts_with("/admin/") => full(json!({"reached": "admin"})),
        "/v1/images/edits" => {
            st.requests.fetch_add(1, Ordering::SeqCst);
            let bnd = radiance_manager::routing::multipart_boundary(&ct).unwrap_or_default();
            let (parts, _) = radiance_manager::routing::multipart_parts(&body, &bnd).unwrap_or_default();
            let mut fields = serde_json::Map::new();
            let mut files = Vec::new();
            for p in parts {
                let data = &body[p.content.clone()];
                match p.filename {
                    Some(f) => files.push(json!({"name": p.name, "filename": f, "bytes": data.len(), "sum": kvsave::sum(data).to_string()})),
                    None => {
                        fields.insert(p.name, json!(String::from_utf8_lossy(data)));
                    }
                }
            }
            full(json!({"fields": fields, "files": files, "bytes": body.len()}))
        }
        _ => {
            st.requests.fetch_add(1, Ordering::SeqCst);
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let delay = Duration::from_millis(v["fake_delay_ms"].as_u64().unwrap_or(0));
            if v["stream"].as_bool() == Some(true) {
                st.in_flight.fetch_add(1, Ordering::SeqCst);
                let sse = Sse {
                    st: st.clone(),
                    left: v["fake_chunks"].as_i64().unwrap_or(5),
                    delay: if delay.is_zero() { Duration::from_millis(20) } else { delay },
                    sleep: None,
                    done: false,
                    model: st.served.clone(),
                };
                let mut r = Response::new(sse.boxed_unsync());
                r.headers_mut().insert("content-type", "text/event-stream".parse().unwrap());
                return r;
            }
            // Counted cancelled when the wait ends early or the server drops this future (a
            // closed connection), whichever comes first.
            struct Pending(Arc<St>, bool);
            impl Drop for Pending {
                fn drop(&mut self) {
                    self.0.in_flight.fetch_sub(1, Ordering::SeqCst);
                    if !self.1 {
                        self.0.cancelled.fetch_add(1, Ordering::SeqCst);
                    }
                }
            }
            st.in_flight.fetch_add(1, Ordering::SeqCst);
            let mut p = Pending(st.clone(), false);
            p.1 = tokio::select! {
                _ = tokio::time::sleep(delay) => true,
                _ = gone.wait() => false,
            };
            drop(p);
            full(json!({"model": st.served, "path": path, "received": v, "xff": xff}))
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 2 && args[1] == FLAG_PROTOCOL {
        println!("{}", std::env::var("FAKE_PROTOCOL").unwrap_or(PROTOCOL_VERSION.to_string()));
        return;
    }
    let get = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();
    let served = get(FLAG_SERVED).unwrap_or_default();
    let conf = get(FLAG_CONFIG).unwrap_or_default();
    let port: u16 = get(FLAG_PORT).and_then(|p| p.parse().ok()).unwrap_or(0);
    let mut opts: BTreeMap<String, String> = BTreeMap::new();
    for k in ["max-num-seqs", "max-queued-requests", "max-waiting-requests"] {
        opts.insert(k.into(), "1".into());
    }
    opts.insert("max-waiting-requests".into(), "0".into());
    if let Ok(text) = std::fs::read_to_string(&conf) {
        for (sec, lines) in parse_ini(&text, &conf).unwrap_or_default() {
            if sec == format!("model:{served}") || sec == "global" {
                for l in lines {
                    opts.insert(l.key, l.value);
                }
            }
        }
    }
    if args.iter().any(|a| a == FLAG_PRINT_CONFIG) {
        if opts.contains_key("bad-option") {
            eprintln!("E radiance.conf: unknown option 'bad-option'");
            std::process::exit(2);
        }
        println!("{:<34} {:<48} [command line]", FLAG_SERVED, served);
        println!("{:<34} {:<48} [command line]", FLAG_PORT, port);
        println!("{:<34} {:<48} [command line]", FLAG_CONFIG, conf);
        for (k, v) in &opts {
            println!("{:<34} {:<48} [radiance.conf [model:{served}]]", format!("--{k}"), v);
        }
        return;
    }
    let num = |k: &str| opts.get(k).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
    println!("I fake worker {served}: pid {}, port {port}", std::process::id());
    if opts.get("fake-fail-start").map(String::as_str) == Some("on") {
        eprintln!("E fake: startup failed on purpose");
        std::process::exit(1);
    }
    let adopt_fd = get(FLAG_ADOPT_FD).and_then(|v| v.parse::<i32>().ok()).unwrap_or(-1);
    let save_fd = get(FLAG_SAVE_FD).and_then(|v| v.parse::<i32>().ok()).unwrap_or(-1);
    let adopted = if adopt_fd >= 0 {
        let p = kvsave::peek(adopt_fd);
        if p.complete && p.served == served { p.entries as i64 } else { 0 }
    } else {
        -1
    };
    println!("I fake: adopted {adopted} entries");
    let st = Arc::new(St {
        served,
        adopted: adopted.into(),
        cancelled: 0.into(),
        requests: 0.into(),
        in_flight: 0.into(),
        save_fd,
    });
    let parent = unsafe { libc::getppid() };
    let save_dir = opts.get("mem-kv-save-dir").cloned();
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    rt.block_on(async move {
        tokio::time::sleep(Duration::from_millis(num("fake-start-ms"))).await;
        let l = tokio::net::TcpListener::bind(("127.0.0.1", port)).await.expect("bind");
        let st2 = st.clone();
        tokio::spawn(async move {
            loop {
                let Ok((s, _)) = l.accept().await else { continue };
                let gone = Arc::new(Gone::default());
                radiance_manager::server::watch_hangup(s.as_raw_fd(), gone.clone());
                let st = st2.clone();
                tokio::spawn(async move {
                    let svc = hyper::service::service_fn(move |r| {
                        let (st, g) = (st.clone(), gone.clone());
                        async move { Ok::<_, Infallible>(handle(st, r, g).await) }
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(hyper_util::rt::TokioIo::new(s), svc)
                        .await;
                });
            }
        });
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        term.recv().await;
        // Orphaned (the manager died: PDEATHSIG): log into the broken pipe, as an engine would,
        // then save to the directory, as an engine's fallback does.
        let alive = manager_alive(parent);
        if let (Some(dir), Ok(t)) = (save_dir.as_ref(), std::env::var("FAKE_TRACE")) {
            let _ = std::fs::create_dir_all(dir);
            let mut st5: libc::stat = unsafe { std::mem::zeroed() };
            let r = unsafe { libc::fstat(FD_CONTROL, &mut st5) };
            let _ = std::fs::write(format!("{dir}/{t}"), format!("alive {alive} ppid {} parent {parent} fd5 {r} mode {:o}",
                unsafe { libc::getppid() }, st5.st_mode));
        }
        if !alive {
            for _ in 0..64 {
                // A failed write is ignored, as the engine's logger does (println! would panic).
                use std::io::Write;
                let _ = writeln!(std::io::stdout(), "I fake: orphaned, saving to the directory");
            }
            if let Some(dir) = save_dir.as_ref() {
                let _ = std::fs::create_dir_all(dir);
                let _ = std::fs::write(format!("{dir}/{}.orphan-saved", st.served), b"1");
            }
            std::process::exit(0);
        }
        // The save at exit: into the manager's memory file, one entry per request served plus one.
        if st.save_fd >= 0 {
            let n = st.requests.load(Ordering::SeqCst) as u64 + 1;
            let _ = kvsave::write_minimal(st.save_fd, &st.served, n);
            println!("I fake: saved {n} entries to the hot cache");
        }
        std::process::exit(0);
    });
}
