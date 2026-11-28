//! radiance-fake-worker: the worker side of the manager contract without a GPU, for the
//! manager's integration tests (manager/tests/e2e.rs). It answers the handshake and
//! `--print-config` from its `[model:NAME]` section, serves a few OpenAI-shaped routes, notices
//! cancellations, adopts a hot cache from the chunks it inherits (descriptor 10 on), and at SIGTERM
//! asks the manager for chunks on the control socket and saves into them (protocol 2).
//!
//! Knobs, as keys of its [model:NAME] section: fake-start-ms (delay before it listens), fake-bind-fail
//! (that many starts fail to bind their port: exit status EXIT_CANNOT_BIND), fake-fail-text (the error line of fake-fail-start),
//! fake-fail-start = on (exits 1 at start), fake-save-entries (the save's size in 4 KiB entries), bad-option (refused by --print-config, as an unknown
//! engine option is), max-num-seqs, max-queued-requests, max-waiting-requests, mem-kv-save-dir, max-model-len
//! (the max_model_len its GET /v1/models reports, 4096 by default).
//! fake-save-ms, fake-save-hangs-from, fake-term-twice-dies and fake-consume shape the save at exit and
//! the adoption (see where they are read).
//! FAKE_PROTOCOL in the environment overrides the protocol version it answers.

use base64::{engine::general_purpose::STANDARD, Engine as _};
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
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::os::fd::AsRawFd;
use std::pin::Pin;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

type RB = UnsyncBoxBody<Bytes, Infallible>;

static CLAIM_TWICE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct St {
    served: String,
    adopted: AtomicI64,
    cancelled: AtomicI64,
    requests: AtomicI64,
    in_flight: AtomicI64,
    hot_cache: bool,
    ready_after_claim: bool,
    report_fail: bool,
    epoch: AtomicI64,
    stale_park_once: std::sync::atomic::AtomicBool,
    park_noop: bool,
    managed: bool,
    link: std::sync::Mutex<Option<Arc<Link>>>,
    vram: Option<(String, std::sync::Mutex<i64>)>,
    vram_weights: bool,
    /// fake-vram-blocks: one block's bytes, and how many it has parked (unmapped) so far.
    vram_blocks: Option<(u64, std::sync::Mutex<u64>)>,
    /// Its context length (max-model-len, else 4096) as an engine's /v1/models reports it, and how
    /// often that was asked.
    max_model_len: i64,
    models_hits: AtomicI64,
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

/// The engine's control link (core/mempress/mlink.cpp): a thread reading the socket, answers
/// matched to requests by id, RECLAIM orders answered after dropping the layer chunks.
struct Link {
    claim_answers: std::sync::Mutex<std::collections::HashMap<String, bool>>,
    next: std::sync::atomic::AtomicU64,
    answers: std::sync::Mutex<std::collections::HashMap<u64, (Vec<std::os::fd::OwnedFd>, u64)>>,
    cv: std::sync::Condvar,
    dead: std::sync::atomic::AtomicBool,
    layers: std::sync::Mutex<Vec<std::os::fd::OwnedFd>>,
    store: std::sync::Mutex<Vec<std::os::fd::OwnedFd>>,
    reclaims: std::sync::atomic::AtomicI64,
    /// PRESSURE lines as they arrived: (tier, level).
    pressure: std::sync::Mutex<Vec<(String, String)>>,
}

/// GIVE <purpose> 1 with `fd` attached (the engine's ManagerLink::give).
fn give_fd(purpose: &str, fd: i32) -> bool {
    let l = format!("{GIVE} {purpose} 1\n");
    unsafe {
        let mut ctl = vec![0u8; libc::CMSG_SPACE(4) as usize];
        let mut iov = libc::iovec { iov_base: l.as_ptr() as *mut libc::c_void, iov_len: l.len() };
        let mut m: libc::msghdr = std::mem::zeroed();
        m.msg_iov = &mut iov;
        m.msg_iovlen = 1;
        m.msg_control = ctl.as_mut_ptr() as *mut libc::c_void;
        m.msg_controllen = ctl.len() as _;
        let c = libc::CMSG_FIRSTHDR(&m);
        (*c).cmsg_level = libc::SOL_SOCKET;
        (*c).cmsg_type = libc::SCM_RIGHTS;
        (*c).cmsg_len = libc::CMSG_LEN(4) as _;
        *(libc::CMSG_DATA(c) as *mut i32) = fd;
        libc::sendmsg(FD_CONTROL, &m, libc::MSG_NOSIGNAL) == l.len() as isize
    }
}

fn send_line(l: &str) -> bool {
    unsafe { libc::send(FD_CONTROL, l.as_ptr() as *const libc::c_void, l.len(), libc::MSG_NOSIGNAL) == l.len() as isize }
}

impl Link {
    fn start(refuse_layer_reclaim: bool) -> Arc<Link> {
        let link = Arc::new(Link {
            claim_answers: Default::default(),
            next: 1.into(),
            answers: Default::default(),
            cv: Default::default(),
            dead: false.into(),
            layers: Default::default(),
            store: Default::default(),
            reclaims: 0.into(),
            pressure: Default::default(),
        });
        let l = link.clone();
        std::thread::spawn(move || {
            use std::os::fd::FromRawFd;
            let mut buf = Vec::new();
            let mut fds: std::collections::VecDeque<std::os::fd::OwnedFd> = Default::default();
            loop {
                let mut data = [0u8; 512];
                let mut ctl = vec![0u8; unsafe { libc::CMSG_SPACE((MAX_CHUNKS * 4) as u32) } as usize];
                let mut iov = libc::iovec { iov_base: data.as_mut_ptr() as *mut libc::c_void, iov_len: data.len() };
                let mut m: libc::msghdr = unsafe { std::mem::zeroed() };
                m.msg_iov = &mut iov;
                m.msg_iovlen = 1;
                m.msg_control = ctl.as_mut_ptr() as *mut libc::c_void;
                m.msg_controllen = ctl.len() as _;
                let n = unsafe { libc::recvmsg(FD_CONTROL, &mut m, libc::MSG_CMSG_CLOEXEC) };
                if n <= 0 {
                    l.dead.store(true, Ordering::SeqCst);
                    l.cv.notify_all();
                    return;
                }
                unsafe {
                    let mut c = libc::CMSG_FIRSTHDR(&m);
                    while !c.is_null() {
                        if (*c).cmsg_level == libc::SOL_SOCKET && (*c).cmsg_type == libc::SCM_RIGHTS {
                            let k = ((*c).cmsg_len as usize - libc::CMSG_LEN(0) as usize) / 4;
                            let p = libc::CMSG_DATA(c) as *const i32;
                            for q in 0..k {
                                fds.push_back(std::os::fd::OwnedFd::from_raw_fd(*p.add(q)));
                            }
                        }
                        c = libc::CMSG_NXTHDR(&m, c);
                    }
                }
                buf.extend_from_slice(&data[..n as usize]);
                while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
                    let line: Vec<u8> = buf.drain(..=nl).collect();
                    let line = String::from_utf8_lossy(&line).to_string();
                    let w: Vec<&str> = line.split_whitespace().collect();
                    match w.as_slice() {
                        [ALIVE, id, n, cb] => {
                            let n: usize = n.parse().unwrap_or(0);
                            let mine: Vec<_> = (0..n).filter_map(|_| fds.pop_front()).collect();
                            l.answers.lock().unwrap().insert(id.parse().unwrap_or(0), (mine, cb.parse().unwrap_or(0)));
                            l.cv.notify_all();
                        }
                        [w0, ..] if *w0 == GRANT || *w0 == REFUSE => {
                            println!("I fake: claim answered: {}", line.trim());
                            l.claim_answers.lock().unwrap().insert(w.get(1).unwrap_or(&"").to_string(), *w0 == GRANT);
                            l.cv.notify_all();
                            if *w0 == GRANT && w.get(1) != Some(&"host-test") && !(CLAIM_TWICE.load(Ordering::SeqCst) && w.get(1).map(|x| x.ends_with("-1")).unwrap_or(false)) {
                                send_line(&format!("{DONE} {}\n", w.get(1).unwrap_or(&"")));
                            }
                        }
                        [RECLAIM, id, purpose] => {
                            let freed = if *purpose == PURPOSE_STORE {
                                // Its "idle segments": every store chunk, handed back before RECLAIMED.
                                use std::os::fd::AsRawFd;
                                let mut v = l.store.lock().unwrap();
                                for f in v.iter() { give_fd(PURPOSE_STORE, f.as_raw_fd()); }
                                let b = v.len() as u64;
                                v.clear();
                                b
                            } else if *purpose == PURPOSE_LAYERS && !refuse_layer_reclaim {
                                let mut v = l.layers.lock().unwrap();
                                let b = v.len() as u64;
                                v.clear();
                                l.reclaims.fetch_add(1, Ordering::SeqCst);
                                b
                            } else {
                                0
                            };
                            send_line(&format!("{RECLAIMED} {id} {freed}\n"));
                        }
                        [PRESSURE, tier, level] => {
                            l.pressure.lock().unwrap().push((tier.to_string(), level.to_string()));
                        }
                        _ => {}
                    }
                }
            }
        });
        link
    }

    /// `ASK <id> <purpose> <bytes>`: the chunks, or None with no answer within a second.
    fn ask(&self, purpose: &str, bytes: u64) -> Option<(Vec<std::os::fd::OwnedFd>, u64)> {
        let id = self.next.fetch_add(1, Ordering::SeqCst);
        if self.dead.load(Ordering::SeqCst) || !send_line(&format!("{ASK} {id} {purpose} {bytes}\n")) {
            return None;
        }
        let until = std::time::Instant::now() + Duration::from_secs(1);
        let mut a = self.answers.lock().unwrap();
        loop {
            if let Some(x) = a.remove(&id) {
                return Some(x);
            }
            if self.dead.load(Ordering::SeqCst) {
                return None;
            }
            let left = until.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return None;
            }
            a = self.cv.wait_timeout(a, left).unwrap().0;
        }
    }
}

async fn handle(st: Arc<St>, req: Request<Incoming>, gone: Arc<Gone>) -> Response<RB> {
    let path = req.uri().path().to_string();
    let ct = req.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let xff = req.headers().get("x-forwarded-for").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let body = req.into_body().collect().await.map(|b| b.to_bytes()).unwrap_or_default();
    match path.as_str() {
        "/health" => {
            let ready = !st.ready_after_claim || st.link.lock().unwrap().as_ref().is_some_and(|l|
                l.claim_answers.lock().unwrap().get(&format!("c-{}-1", std::process::id())) == Some(&true));
            let mut r=full(json!({"status":if ready {"ok"} else {"starting"}}));
            if !ready { *r.status_mut()=hyper::StatusCode::SERVICE_UNAVAILABLE; }
            r
        },
        "/server_info" => full(json!({"model": st.served})),
        // The engine's own model card (core/server: owned_by radiance, max_model_len).
        "/v1/models" => {
            st.models_hits.fetch_add(1, Ordering::SeqCst);
            full(json!({"object": "list", "data": [{"id": st.served, "object": "model", "owned_by": "radiance",
                                                     "max_model_len": st.max_model_len}]}))
        }
        "/fake/state" => full(json!({
            "served": st.served, "pid": std::process::id(),
            "adopted_entries": st.adopted.load(Ordering::SeqCst),
            "cancelled": st.cancelled.load(Ordering::SeqCst),
            "requests": st.requests.load(Ordering::SeqCst),
            "in_flight": st.in_flight.load(Ordering::SeqCst),
            "layer_chunks": st.link.lock().unwrap().as_ref().map(|l| l.layers.lock().unwrap().len()).unwrap_or(0),
            "reclaims": st.link.lock().unwrap().as_ref().map(|l| l.reclaims.load(Ordering::SeqCst)).unwrap_or(0),
            // What the manager said of the card's pressure, in order; null: this worker has no link.
            "pressure": st.link.lock().unwrap().as_ref().map(|l| l.pressure.lock().unwrap().iter().map(|(t, v)| format!("{t} {v}")).collect::<Vec<_>>()),
            // How it was launched: the executable, its arguments and RADIANCE_HOME.
            "exe": std::env::current_exe().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
            "args": std::env::args().skip(1).collect::<Vec<_>>(),
            "radiance_home": std::env::var("RADIANCE_HOME").ok(),
            "models_hits": st.models_hits.load(Ordering::SeqCst),
        })),
        // fake-vram-blocks (phase 3e): what an engine sends for its weights' blocks. unmapped: a
        // park of block 0 (unmapped and flushed); ask: the restore's ask for it; filled: whole again.
        "/fake/vram/unmapped" | "/fake/vram/ask" | "/fake/vram/filled" => {
            let link = st.link.lock().unwrap().clone();
            let got = match (link, path.as_str()) {
                (Some(_), "/fake/vram/unmapped") => send_line(&format!("{UNMAPPED} wkey 0-0\n")) as i64,
                (Some(_), "/fake/vram/filled") => send_line(&format!("{FILLED} wkey\n")) as i64,
                (Some(l), _) => l.ask("vram/wkey/0/1", 2 << 20).map(|(f, _)| f.len() as i64).unwrap_or(-1),
                (None, _) => -1,
            };
            full(json!({"got": got}))
        }
        "/fake/crash" => std::process::exit(3),
        // Leaves on its own, as an exit order does (rung 4): no STOP byte.
        "/fake/exit" => {
            unsafe { libc::kill(libc::getpid(), libc::SIGTERM) };
            full(json!({"exiting": true}))
        }
        // A park order (phase 3c, fake-vram-gib): what it names comes off the fake card's "used".
        "/admin/mem/park" if st.vram.is_some() => {
            if st.vram_weights && st.in_flight.load(Ordering::SeqCst)>0 {
                println!("I fake: busy park attempted");
                let mut r=full(json!({"reason":"activated"}));*r.status_mut()=hyper::StatusCode::CONFLICT;return r;
            }
            let (dev, held) = st.vram.as_ref().unwrap();
            let j: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            if st.stale_park_once.swap(false,Ordering::SeqCst) {st.epoch.fetch_add(1,Ordering::SeqCst);}
            if j["engine_epoch"].as_i64()!=Some(st.epoch.load(Ordering::SeqCst)) {
                println!("I fake: stale park rejected without freeing memory");
                let mut r=full(json!({"reason":REASON_STALE_EPOCH}));*r.status_mut()=hyper::StatusCode::CONFLICT;return r;
            }
            if st.park_noop {
                println!("I fake: park returned zero without freeing memory");
                return full(json!({"vram_freed":0}));
            }
            let want: i64 = j["items"].as_array().map(|a| a.iter().filter_map(|i| i["bytes"].as_i64()).sum()).unwrap_or(0);
            let mut h = held.lock().unwrap();
            let freed = want.min(*h);
            *h -= freed;
            if let Some((block, parked)) = st.vram_blocks.as_ref() {
                // Its weights are the manager's blocks (fake-vram-blocks): a park unmaps whole
                // blocks, from the first on, and reports them; the memory is the manager's to free.
                let n = (freed as u64).div_ceil(*block);
                let mut p = parked.lock().unwrap();
                if n > 0 {
                    send_line(&format!("{UNMAPPED} wkey {}-{}\n", *p, *p + n - 1));
                }
                *p += n;
            } else {
                let used_p = format!("{dev}/mem_info_vram_used");
                let used: i64 = std::fs::read_to_string(&used_p).ok().and_then(|t| t.trim().parse().ok()).unwrap_or(0);
                let _ = std::fs::write(&used_p, (used - freed).to_string());
            }
            println!("I fake: park order {} freed {freed}", j["order_id"]);
            full(json!({"vram_freed": freed}))
        }
        // Its report (fake-vram-gib), as an engine's GET /admin/mem: what an arbiter plans over.
        "/admin/mem" if st.vram.is_some() => {
            if st.report_fail {let mut r=full(json!({"error":"report unavailable"}));*r.status_mut()=hyper::StatusCode::SERVICE_UNAVAILABLE;return r;}
            let (_, held) = st.vram.as_ref().unwrap();
            let g = *held.lock().unwrap();
            let weights = st.vram_weights;
            full(json!({"state": "warm", "in_flight": st.in_flight.load(Ordering::SeqCst), "last_active_ns": 1u64,
                        "engine_epoch": st.epoch.load(Ordering::SeqCst), "executors": ["kv", "weights"],
                        "extents": [{"id": 1, "gen": 0, "class": if weights { "weights" } else { "kv_idle" }, "state": "resident",
                                     "vram_bytes": g, "host_bytes": 0, "last_use_ns": 5, "pins": 0, "clean": true,
                                     "source": "LayoutCache", "owner_sub": 1, "slack": 0, "weight": if weights { 3 } else { 0 },
                                     "depth": 0, "last_restore_ns": 0}],
                        "tiers": {"vram": {"self": {"resident": g}}}}))
        }
        ROUTE_IMAGE_EXPERIMENT => {
            let request: Value = serde_json::from_slice(&body).unwrap_or_default();
            let settings = &request["settings"];
            let opening_steps = request.get("opening_steps").map_or(Some(2), Value::as_u64);
            if !xff.is_empty() || request["schema_version"] != EXPERIMENT_SCHEMA
                || settings["model"] != st.served
                || !matches!(opening_steps, Some(2 | 5 | 6)) {
                let mut response = full(json!({"error":"invalid experiment worker request"}));
                *response.status_mut() = hyper::StatusCode::BAD_REQUEST;
                return response;
            }
            st.requests.fetch_add(1, Ordering::SeqCst);
            let opening_steps = opening_steps.unwrap();
            let steps = settings["steps"].as_u64().unwrap_or(3) + opening_steps - 2;
            let checkpoint_step = request["checkpoint_b64"].as_str()
                .and_then(|value| STANDARD.decode(value).ok())
                .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
                .filter(|checkpoint| checkpoint["opening_steps"].as_u64().unwrap_or(2) == opening_steps)
                .and_then(|checkpoint| checkpoint["step"].as_u64());
            let png = if settings["prompt"] == "fixture truncated preview" {
                "iVBORw0KGgoAAAANSUhEUg=="
            } else {
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOI8/YAAAH8APJ9MQ0ZAAAAAElFTkSuQmCC"
            };
            let mut boundary = json!({
                "schema_version": EXPERIMENT_SCHEMA, "steps": steps, "seed": settings["seed"],
                "preview_content_type": "image/png", "preview_b64": png,
                "checkpoint_content_type": "application/octet-stream",
            });
            let step = match (request["action"].as_str(), checkpoint_step) {
                (Some("initial"), _) => {
                    if settings["prompt"] == "fixture wait for release" {
                        let stage = std::path::Path::new(request["checkpoint_stage_path"].as_str().unwrap());
                        let release = stage.parent().unwrap().parent().unwrap().join(".test-release");
                        let ready = tokio::time::timeout(Duration::from_secs(5), async {
                            while !release.exists() {
                                tokio::time::sleep(Duration::from_millis(10)).await;
                            }
                        }).await;
                        if ready.is_err() {
                            let mut response = full(json!({"error":"fixture creation timed out"}));
                            *response.status_mut() = hyper::StatusCode::SERVICE_UNAVAILABLE;
                            return response;
                        }
                    }
                    0
                }
                (Some("reference"), _) => {
                    boundary["step"] = json!(steps);
                    boundary["preview_kind"] = json!("final");
                    boundary["tensor_digests"] = json!((1..=steps)
                        .map(|step| format!("fnv1a64:{step:016x}")).collect::<Vec<_>>());
                    return full(boundary);
                }
                (Some("noise_preview"), Some(current)) => {
                    boundary["step"] = json!(current);
                    boundary["noise"] = request["noise"].clone();
                    boundary["mask_b64"] = json!(png);
                    return full(boundary);
                }
                (Some("detail"), Some(current)) if current >= steps => {
                    let detail = &request["detail"];
                    let target = detail["step"].as_u64().unwrap();
                    let layers = detail["layers"].as_array().unwrap();
                    for layer in layers {
                        assert!(std::path::Path::new(layer.as_str().unwrap()).is_file());
                    }
                    let completed = detail["resume_path"].as_str().map_or(0, |path| {
                        let saved: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
                        assert_eq!(&saved["layers"], &detail["layers"]);
                        saved["step"].as_u64().unwrap()
                    });
                    assert!((1..=12).contains(&(target - completed)));
                    let stage = std::path::Path::new(request["checkpoint_stage_path"].as_str().unwrap());
                    let mut resume = std::fs::OpenOptions::new().write(true).create_new(true)
                        .mode(0o600).open(stage).unwrap();
                    write!(resume, "{}", json!({"step":target,"layers":layers})).unwrap();
                    resume.sync_all().unwrap();

                    let mut tile = Vec::new();
                    {
                        let mut encoder = png::Encoder::new(&mut tile, 1, 1);
                        encoder.set_color(png::ColorType::Rgb);
                        let mut writer = encoder.write_header().unwrap();
                        writer.write_image_data(&[target as u8, layers.len() as u8, 100]).unwrap();
                    }
                    return full(json!({
                        "schema_version":EXPERIMENT_SCHEMA, "step": target, "seed": 97,
                        "x":detail["x"], "y":detail["y"],
                        "width":detail["width"], "height":detail["height"],
                        "tile_b64": STANDARD.encode(tile), "denoiser_evaluations": target - completed,
                    }));
                }
                (Some("advance"), Some(current)) => {
                    tokio::time::sleep(Duration::from_millis(75)).await;
                    current + 1
                }
                _ => {
                    let mut response = full(json!({"error":"invalid test checkpoint"}));
                    *response.status_mut() = hyper::StatusCode::BAD_REQUEST;
                    return response;
                }
            };
            boundary["step"] = json!(step);
            if settings["prompt"] != "fixture no tensor digest" {
                boundary["tensor_digest"] = json!(format!("fnv1a64:{step:016x}"));
            }
            if step > 0 {
                boundary["lane_ms"] = json!(75.0);
            }
            boundary["preview_kind"] = json!(if step == 0 {
                "initial_noise"
            } else if step == steps {
                "final"
            } else if step > steps {
                "refined_image"
            } else {
                "clean_estimate"
            });
            let stage = std::path::Path::new(request["checkpoint_stage_path"].as_str().unwrap());
            let mut checkpoint = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600)
                .open(stage).unwrap();
            if settings["prompt"] != "fixture bad artifact" {
                write!(checkpoint, "{}", json!({
                    "step":step, "settings":settings, "opening_steps":opening_steps,
                })).unwrap();
            }
            checkpoint.sync_all().unwrap();
            std::fs::File::open(stage.parent().unwrap()).unwrap().sync_all().unwrap();
            boundary["checkpoint_write_ms"] = json!(1.0);
            boundary["noise"] = request["noise"].clone();
            full(boundary)
        }
        p if p.starts_with("/admin/") => full(json!({"reached": "admin"})),
        "/v1/images/generations" | "/v1/images/edits" if serde_json::from_slice::<serde_json::Value>(&body).ok().is_some_and(|v|v["fake_mcp_image"]==true) => {
            st.requests.fetch_add(1, Ordering::SeqCst);
            let request: serde_json::Value=serde_json::from_slice(&body).unwrap();
            full(json!({"seed":42,"request":request,"data":[{"b64_json":"iVBORw0KGgpmaXh0dXJl","seed":42}]}))
        }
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
            // An engine-side pre-admission allocation: the manager owns this HTTP request,
            // but no inference kernel is running. Its idle extents remain safe to park.
            if let Some(gib) = v["fake_admission_claim_gib"].as_i64() {
                let busy=v["fake_admission_busy"]==true;
                if busy {st.in_flight.fetch_add(1,Ordering::SeqCst);}
                let link=st.link.lock().unwrap().as_ref().unwrap().clone();
                let verb = if v["fake_request_claim"] == true { CLAIM_REQUEST } else { CLAIM };
                let granted=tokio::task::spawn_blocking(move || {
                    let id=format!("admission-{}-{}",std::process::id(),link.next.fetch_add(1,Ordering::SeqCst));
                    send_line(&format!("{verb} {id} {} pre-admission allocation\n",gib << 30));
                    let until=std::time::Instant::now()+Duration::from_secs(10);
                    let mut answers=link.claim_answers.lock().unwrap();
                    loop {
                        if let Some(ok)=answers.remove(&id) { return ok; }
                        let left=until.saturating_duration_since(std::time::Instant::now());
                        if left.is_zero(){return false;}
                        answers=link.cv.wait_timeout(answers,left).unwrap().0;
                    }
                }).await.unwrap();
                if busy {st.in_flight.fetch_sub(1,Ordering::SeqCst);}
                if !granted {let mut r=full(json!({"error":"admission claim refused"}));*r.status_mut()=hyper::StatusCode::SERVICE_UNAVAILABLE;return r;}
            }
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
    // fake-bind-fail = N: the first N starts end as an engine's does when its port is taken.
    let bind_fail = num("fake-bind-fail");
    if bind_fail > 0 {
        let mark = format!("{conf}.{served}.bind-failures");
        let done = std::fs::read_to_string(&mark).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
        if done < bind_fail {
            let _ = std::fs::write(&mark, format!("{}", done + 1));
            // The contract's signal is the exit status; the log line says something else on purpose.
            eprintln!("E server: 127.0.0.1:{port} is taken");
            std::process::exit(EXIT_CANNOT_BIND);
        }
    }
    if opts.get("fake-fail-start").map(String::as_str) == Some("on") {
        // fake-fail-text: the last error line of the failed start.
        eprintln!("{}", opts.get("fake-fail-text").map(String::as_str).unwrap_or("E fake: startup failed on purpose"));
        std::process::exit(1);
    }
    let hot_cache = get(FLAG_HOT_CACHE).as_deref() == Some("on");
    let n_adopt: i32 = get(FLAG_ADOPT_CHUNKS).and_then(|v| v.parse().ok()).unwrap_or(0);
    let chunk: u64 = get(FLAG_CHUNK_MIB).and_then(|v| v.parse::<u64>().ok()).unwrap_or(256) << 20;
    let adopted = if !hot_cache {
        -1
    } else {
        let fds: Vec<i32> = (0..n_adopt).map(|k| FD_CHUNK0 + k).collect();
        let p = kvsave::peek_chunks(kvsave::Chunks { fds: &fds, chunk });
        if p.complete && p.served == served { p.entries as i64 } else { 0 }
    };
    // fake-consume = on: what it adopted it loads, and a loaded record's pages are punched out of
    // the chunks, as an engine's are (SavedFile::release): the save is used up by its reader.
    if adopted > 0 && opts.get("fake-consume").map(String::as_str) == Some("on") {
        let fds: Vec<i32> = (0..n_adopt).map(|k| FD_CHUNK0 + k).collect();
        let c = kvsave::Chunks { fds: &fds, chunk };
        let _ = c.punch(KVSAVE_HEADER_BYTES as u64, adopted as u64 * 4096);
    }
    println!("I fake: adopted {adopted} entries");
    let save_ms = num("fake-save-ms");
    let term_twice_dies = opts.get("fake-term-twice-dies").map(String::as_str) == Some("on");
    let save_hangs = {
        let from = num("fake-save-hangs-from");
        let mark = format!("{conf}.{served}.starts");
        let starts = std::fs::read_to_string(&mark).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) + 1;
        let _ = std::fs::write(&mark, format!("{starts}"));
        from > 0 && starts >= from
    };
    let st = Arc::new(St {
        served,
        adopted: adopted.into(),
        cancelled: 0.into(),
        requests: 0.into(),
        in_flight: 0.into(),
        hot_cache,
        ready_after_claim: opts.contains_key("fake-ready-after-claim"),
        report_fail: opts.contains_key("fake-report-fail"),
        epoch: 7.into(),
        stale_park_once: opts.contains_key("fake-stale-park-once").into(),
        park_noop: opts.contains_key("fake-park-noop"),
        managed: args.iter().any(|a| a == FLAG_MANAGER_LINK),
        link: Default::default(),
        vram: opts.get("fake-vram-gib").and_then(|v| v.parse::<i64>().ok())
            .map(|g| (opts.get("mem-device").cloned().unwrap_or_default(), std::sync::Mutex::new(g << 30))),
        vram_weights: opts.get("fake-vram-class").map(|c| c == "weights").unwrap_or(false),
        vram_blocks: opts.get("fake-vram-blocks").map(|_| (num("fake-vram-block-mib").max(2) << 20, Default::default())),
        max_model_len: opts.get("max-model-len").and_then(|v| v.parse().ok()).unwrap_or(4096),
        models_hits: 0.into(),
    });
    let save_dir = opts.get("mem-kv-save-dir").cloned();
    let save_entries: Option<u64> = opts.get("fake-save-entries").and_then(|v| v.parse().ok());
    let layer_mib: Option<u64> = opts.get("fake-layer-copy-mib").and_then(|v| v.parse().ok());
    let hold_host_claim = opts.get("fake-hold-host-claim").is_some_and(|v| v == "on");
    let host_claim_mib: Option<u64> = opts.get("fake-host-claim-mib").and_then(|v| v.parse().ok());
    let claim_gib: Option<i64> = opts.get("fake-claim-gib").and_then(|v| v.parse().ok());
    let event_gib: Option<String> = opts.get("fake-event-gib").cloned();
    let vram_blocks: Option<u64> = opts.get("fake-vram-blocks").and_then(|v| v.parse().ok());
    let store_mib: Option<u64> = opts.get("fake-store-mib").and_then(|v| v.parse().ok());
    // fake-claims = 8,24: runtime claims (GiB) sent back to back, none committed on the fake card.
    let claims: Vec<i64> = opts.get("fake-claims").map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
    let weights = opts.get("fake-vram-class").map(|c| c == "weights").unwrap_or(false);
    let claim_twice = opts.get("fake-claim-twice").is_some();
    CLAIM_TWICE.store(claim_twice, Ordering::SeqCst);
    let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
    let refuse_layer_reclaim = opts.get("fake-refuse-layer-reclaim").is_some();
    rt.block_on(async move {
        tokio::time::sleep(Duration::from_millis(num("fake-start-ms"))).await;
        let l = tokio::net::TcpListener::bind(("127.0.0.1", port)).await.expect("bind");
        let st2 = st.clone();
        tokio::spawn(async move {
            loop {
                let Ok((s, _)) = l.accept().await else { continue };
                let gone = Arc::new(Gone::default());
                let watch = radiance_manager::server::watch_hangup(s.as_raw_fd(), gone.clone());
                let st = st2.clone();
                tokio::spawn(async move {
                    let _watch = watch;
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
        // The control link, and the RAM copies of "parked layers" (fake-layer-copy-mib).
        // As an engine: only one the manager started (--manager-link) uses descriptor FD_CONTROL.
        let link = if st.managed { Some(Link::start(refuse_layer_reclaim)) } else { None };
        if let (Some(l), Some(mib)) = (link.as_ref(), layer_mib) {
            if let Some((fds, _)) = l.ask(PURPOSE_LAYERS, mib << 20) {
                println!("I fake: holding {} layer-copy chunks", fds.len());
                l.layers.lock().unwrap().extend(fds);
            }
        }
        *st.link.lock().unwrap() = link.clone();
        // A host claim (fake-host-claim-mib): the manager makes room before the "allocation".
        if let (Some(l), Some(mib)) = (link.as_ref(), host_claim_mib) {
            let t0 = std::time::Instant::now();
            let key = "host-test";
            send_line(&format!("{HOST_CLAIM} {key} {}\n", mib << 20));
            let (mut answers, _) = l.cv.wait_timeout_while(l.claim_answers.lock().unwrap(),
                std::time::Duration::from_secs(3), |a| !a.contains_key(key)).unwrap();
            let got = answers.remove(key) == Some(true);
            if !hold_host_claim { send_line(&format!("{HOST_DONE} {key}\n")); }
            println!("I fake: host claim of {mib} MiB answered {got} in {} ms", t0.elapsed().as_millis());
        }
        // Phase 3c (fake-vram-gib): this worker's idle KV pushed as extents, parkable.
        if let (Some(_), Some((_, held))) = (link.as_ref(), st.vram.as_ref()) {
            use radiance_manager::policy::*;
            let g = *held.lock().unwrap();
            // fake-event-gib = A,B,...: what its pushed events say it holds, one event each 300 ms
            // apart, where its report (GET /admin/mem) says fake-vram-gib. Without it: one event
            // that says what the report does.
            let said: Vec<i64> = event_gib.as_ref().map(|v| v.split(',').filter_map(|x| x.trim().parse::<i64>().ok()).map(|x| x << 30).collect())
                .unwrap_or_else(|| vec![g]);
            for (k, g) in said.into_iter().enumerate() {
            if k > 0 {
                std::thread::sleep(Duration::from_millis(300));
            }
            // fake-vram-class = weights: layers (rung 3, an idle engine's only) instead of idle KV.
            let ext = Extent { id: 1, cls: if weights { CLASS_WEIGHTS } else { CLASS_KV_IDLE }, state: STATE_RESIDENT,
                               vram_bytes: g, last_use_ns: 5, clean: true, source: SOURCE_LAYOUT_CACHE, owner_sub: 1,
                               weight: if weights { WEIGHT_LAYER } else { 0 }, ..Default::default() };
            let me = EngineView { model: st.served.clone(), last_active_ns: 1, committed: g, engine_epoch: 7,
                                  extents: vec![ext], ..Default::default() };
            let mut ev = serde_json::to_value(&me).unwrap();
            ev.as_object_mut().unwrap().remove("id");
            send_line(&format!("EVENT extents {ev}\n"));
            }
        }
        // Phase 3d (fake-store-mib): host-store segments on the pool, one chunk an ASK; the first
        // is handed back after 300 ms (GIVE), the rest stay until a RECLAIM store.
        if let (Some(l), Some(mib)) = (link.as_ref(), store_mib) {
            for _ in 0..mib {
                if let Some((fds, _)) = l.ask(PURPOSE_STORE, 1 << 20) {
                    l.store.lock().unwrap().extend(fds);
                }
            }
            println!("I fake: holding {} store chunks", l.store.lock().unwrap().len());
            let l2 = l.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(300));
                use std::os::fd::AsRawFd;
                let f = l2.store.lock().unwrap().pop();
                if let Some(f) = f {
                    give_fd(PURPOSE_STORE, f.as_raw_fd());
                    println!("I fake: gave one store chunk back");
                }
            });
        }
        if link.is_some() {
            for (k, g) in claims.iter().enumerate() {
                send_line(&format!("{CLAIM} c-{}-r{k} {} runtime claim {k}\n", std::process::id(), g << 30));
            }
        }
        // Phase 3e (fake-vram-blocks = N): its weights pool as N blocks of one 2 MiB granule each
        // under the layout key "wkey", then FILLED once "loaded".
        if let (Some(l), Some(n)) = (link.as_ref(), vram_blocks) {
            // fake-vram-block-mib: each block's size (2 MiB, one granule, by default).
            let per = (num("fake-vram-block-mib").max(2) >> 1).to_string();
            let sizes = vec![per.as_str(); n as usize].join(",");
            let got = l.ask(&format!("vram/wkey/0/{sizes}"), 2 << 20);
            let (n_got, cb) = got.map(|(f, cb)| (f.len(), cb)).unwrap_or((0, 0));
            println!("I fake: vram blocks: {n_got} of {n}{}", if cb & 1 == 1 { ", filled" } else { ", fresh" });
            send_line(&format!("{FILLED} wkey\n"));
        }
        // Phase 3c (fake-claim-gib): a claim for VRAM, arbitrated by the manager.
        if let (Some(_), Some(g)) = (link.as_ref(), claim_gib) {
            // (With fake-claim-twice the first is a startup claim, as an engine's is before its carve's.)
            let why = if claim_twice { "the startup of fake" } else { "fake claim" };
            send_line(&format!("{CLAIM} c-{}-1 {} {why}\n", std::process::id(), g << 30));
            // fake-claim-twice: a second claim before the first's DONE (a startup claim, then the
            // KV carve's): the GRANT handler's DONE is held back for claim 1.
            if claim_twice {
                std::thread::sleep(Duration::from_millis(100));
                send_line(&format!("{CLAIM} c-{}-2 {} fake second claim\n", std::process::id(), g << 30));
            }
        }
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        term.recv().await;
        {
            // Into a possibly dead pipe (the manager died: PDEATHSIG); println! would panic.
            use std::io::Write;
            let _ = writeln!(std::io::stdout(), "I fake: SIGTERM 1");
        }
        // Every further SIGTERM is counted in the log. fake-term-twice-dies = on: the second one
        // kills it mid-save, as it killed an engine whose handler was installed with SA_RESETHAND
        // (audit 2026-11-16 §3.1): what a manager that signals a stopping worker again costs.
        tokio::spawn(async move {
            let mut n = 1;
            while term.recv().await.is_some() {
                n += 1;
                use std::io::Write;
                let _ = writeln!(std::io::stdout(), "I fake: SIGTERM {n}");
                if term_twice_dies {
                    unsafe {
                        libc::signal(libc::SIGTERM, libc::SIG_DFL);
                        libc::kill(libc::getpid(), libc::SIGTERM);
                    }
                }
            }
        });
        // The save at exit, one entry per request served plus one: into the chunks the manager
        // gives; with none (no room) or no answer (the manager died: PDEATHSIG), to the
        // directory, as an engine's fallback does, after logging into a possibly dead pipe.
        let n = save_entries.unwrap_or(st.requests.load(Ordering::SeqCst) as u64 + 1);
        if st.hot_cache {
            let bytes = 4096 + n * 4096 + 4096;
            let got = link.as_ref().and_then(|l| l.ask(PURPOSE_KV, bytes));
            if let Some((fds, chunk)) = got.as_ref().filter(|(f, _)| !f.is_empty()) {
                use std::os::fd::AsRawFd;
                let raw: Vec<i32> = fds.iter().map(|f| f.as_raw_fd()).collect();
                // fake-save-ms: the save takes this long, its first record written at once and the
                // header (what makes it complete) last, as an engine's is. fake-save-hangs-from = K:
                // from this worker's K-th start on, the save never finishes.
                if save_ms > 0 || save_hangs {
                    let c = kvsave::Chunks { fds: &raw, chunk: *chunk };
                    let _ = c.write_at(&[0u8; KVSAVE_HEADER_BYTES], 0);
                    let _ = c.write_at(&[0x5au8; 4096], KVSAVE_HEADER_BYTES as u64);
                    {
                        use std::io::Write;
                        let _ = writeln!(std::io::stdout(), "I fake: saving");
                    }
                    if save_hangs {
                        loop {
                            tokio::time::sleep(Duration::from_secs(3600)).await;
                        }
                    }
                    tokio::time::sleep(Duration::from_millis(save_ms)).await;
                }
                let _ = kvsave::write_minimal(kvsave::Chunks { fds: &raw, chunk: *chunk }, &st.served, n);
                println!("I fake: saved {n} entries to the hot cache ({} chunks)", raw.len());
                std::process::exit(0);
            }
            let why = if got.is_none() { "orphan" } else { "no-room" };
            for _ in 0..64 {
                // A failed write is ignored, as the engine's logger does (println! would panic).
                use std::io::Write;
                let _ = writeln!(std::io::stdout(), "I fake: saving to the directory ({why})");
            }
            if let Some(dir) = save_dir.as_ref() {
                let _ = std::fs::create_dir_all(dir);
                let _ = std::fs::write(format!("{dir}/{}.dir-saved", st.served), why);
            }
        }
        std::process::exit(0);
    });
}
