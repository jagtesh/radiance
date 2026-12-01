//! The public endpoint (docs/MANAGER.md §4): keys, routing, the hold, and the proxy, with client
//! disconnects propagated to the worker.

use crate::manager::{Gone, Lease, Manager, Refusal, State};
use crate::routing::{self, IdKind, JsonRoute, Target};
use bytes::Bytes;
use http_body_util::{combinators::UnsyncBoxBody, BodyExt, Full, Limited};
use hyper::body::{Body, Frame, Incoming};
use hyper::header::{HeaderMap, HeaderName, HeaderValue};
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::unix::AsyncFd;
use tokio::io::Interest;

pub type RespBody = UnsyncBoxBody<Bytes, std::io::Error>;
pub type Resp = Response<RespBody>;

pub(crate) fn full(b: impl Into<Bytes>) -> RespBody {
    Full::new(b.into()).map_err(|e: Infallible| match e {}).boxed_unsync()
}

pub(crate) fn json_resp(status: StatusCode, v: &Value) -> Resp {
    let mut r = Response::new(full(serde_json::to_vec(v).unwrap()));
    *r.status_mut() = status;
    r.headers_mut().insert("content-type", HeaderValue::from_static("application/json; charset=utf-8"));
    r
}

/// OpenAI's error envelope, which the clients (the MCP adapter among them) read.
pub(crate) fn error(status: StatusCode, kind: &str, msg: &str) -> Resp {
    json_resp(status, &json!({ "error": { "message": msg, "type": kind, "code": status.as_u16() } }))
}

fn retry_after(mut r: Resp, s: i64) -> Resp {
    r.headers_mut().insert("retry-after", HeaderValue::from_str(&s.to_string()).unwrap());
    r
}

fn text(status: StatusCode, t: &str) -> Resp {
    let mut r = Response::new(full(t.to_string()));
    *r.status_mut() = status;
    r.headers_mut().insert("content-type", HeaderValue::from_static("text/plain; charset=utf-8"));
    r
}

// The duplicate must not outlive the HTTP connection. Otherwise an errored/cancelled
// connection can leave a live TCP socket with nobody reading requests from it.
pub struct HangupWatch(tokio::task::JoinHandle<()>);
impl Drop for HangupWatch {
    fn drop(&mut self) { self.0.abort(); }
}

/// Watches a client socket for hang-up (EPOLLRDHUP) while its requests are held or proxied.
pub fn watch_hangup(raw: std::os::fd::RawFd, gone: Arc<Gone>) -> Option<HangupWatch> {
    let dup = unsafe { libc::fcntl(raw, libc::F_DUPFD_CLOEXEC, 0) };
    if dup < 0 {
        return None;
    }
    let fd = unsafe { OwnedFd::from_raw_fd(dup) };
    Some(HangupWatch(tokio::spawn(async move {
        // Safe: `fd` is our own duplicate, owned by the AsyncFd until it is dropped.
        let Ok(afd) = (unsafe { AsyncFd::register_with_interest(fd, Interest::READABLE) }) else { return };
        loop {
            let Ok(mut g) = afd.readable().await else { return };
            if g.ready().is_read_closed() {
                gone.set();
                return;
            }
            // Data (a pipelined request, a body still arriving): not a hang-up.
            g.clear_ready();
            if gone.is_set() {
                return;
            }
        }
    })))
}

pub async fn serve(mgr: Arc<Manager>, listener: tokio::net::TcpListener) {
    let max = mgr.cfg().manager.int("max-connections") as usize;
    let sem = Arc::new(tokio::sync::Semaphore::new(max));
    loop {
        let permit = match sem.clone().acquire_owned().await {
            Ok(p) => p,
            Err(_) => return,
        };
        let (stream, peer) = match listener.accept().await {
            Ok(x) => x,
            Err(e) => {
                mgr.log(&format!("accept: {e}"));
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let gone = Arc::new(Gone::default());
        let watch = watch_hangup(stream.as_raw_fd(), gone.clone());
        let m = mgr.clone();
        let header_timeout = Duration::from_secs(m.cfg().manager.int("client-header-timeout-s") as u64);
        tokio::spawn(async move {
            let _watch = watch; // Also aborted if this connection task is cancelled or panics.
            let log = m.clone();
            let svc = hyper::service::service_fn(move |req| {
                let (m, gone) = (m.clone(), gone.clone());
                async move { Ok::<_, Infallible>(handle(m, req, peer, gone).await) }
            });
            let conn = hyper::server::conn::http1::Builder::new()
                .timer(hyper_util::rt::TokioTimer::new())
                .header_read_timeout(header_timeout)
                .keep_alive(true)
                .serve_connection(hyper_util::rt::TokioIo::new(stream), svc);
            if let Err(e) = conn.await { log.log(&format!("HTTP connection {peer} ended: {e}")); }
            drop(permit);
        });
    }
}

fn header<'a>(h: &'a HeaderMap, k: &str) -> Option<&'a str> {
    h.get(k).and_then(|v| v.to_str().ok())
}

pub(crate) fn loopback(peer: &SocketAddr) -> bool {
    match peer.ip() {
        std::net::IpAddr::V4(a) => a.is_loopback(),
        std::net::IpAddr::V6(a) => a.is_loopback() || a.to_ipv4_mapped().is_some_and(|x| x.is_loopback()),
    }
}

async fn handle(m: Arc<Manager>, req: Request<Incoming>, peer: SocketAddr, gone: Arc<Gone>) -> Resp {
    let path = req.uri().path().to_string();
    let method = req.method().clone();
    if path == "/mcp" || path.starts_with("/mcp/") {
        return crate::mcp::handle(m, req, peer).await;
    }
    if method == Method::OPTIONS {
        let mut r = Response::new(full(""));
        *r.status_mut() = StatusCode::NO_CONTENT;
        let h = r.headers_mut();
        h.insert("access-control-allow-origin", HeaderValue::from_static("*"));
        h.insert("access-control-allow-methods", HeaderValue::from_static("GET, POST, PUT, DELETE, OPTIONS"));
        h.insert("access-control-allow-headers", HeaderValue::from_static("*"));
        return r;
    }
    if path == "/health" {
        return text(StatusCode::OK, "OK");
    }
    if method == Method::GET {
        if let Some(asset) = crate::experiments::ui(&path) {
            return asset;
        }
    }
    let cfg = m.cfg();
    // Manager control is loopback only, and from there needs no key (scripts on this host).
    if method == Method::POST && path.starts_with("/manager/") {
        if cfg.manager.on("admin-loopback-only") && !loopback(&peer) {
            return error(StatusCode::FORBIDDEN, "permission_error", "manager control is loopback only");
        }
        return control(&m, &path, req.uri().query()).await;
    }
    if !routing::authorized(&cfg.api_keys, header(req.headers(), "authorization"), header(req.headers(), "x-api-key")) {
        let mut r = error(StatusCode::UNAUTHORIZED, "authentication_error", "a valid API key is required");
        r.headers_mut().insert("www-authenticate", HeaderValue::from_static("Bearer"));
        return r;
    }
    if routing::canonical_path(&path).is_some_and(|p| crate::experiments::matches(&p)) {
        let mut response = crate::experiments::handle(m, req, &path, peer).await;
        response.headers_mut().insert("cache-control", HeaderValue::from_static("private, no-store"));
        return response;
    }
    // Decided on the canonical path (decoded, slashes joined, dot segments resolved): what a
    // worker could read the path as, not how it was spelled.
    if routing::is_admin(&path) {
        return error(StatusCode::FORBIDDEN, "permission_error", "worker control endpoints are not proxied");
    }
    if let Some(route) = crate::litellm::Route::resolve(&method, &path) {
        return route.handle(m, req, peer).await;
    }
    match (method.clone(), path.as_str()) {
        (Method::GET, "/v1/models") => return models(&m, None),
        (Method::GET, p) if p.starts_with("/v1/models/") => return models(&m, Some(&p["/v1/models/".len()..])),
        (Method::GET, "/running") => return running(&m),
        (Method::GET, "/manager/status") => return json_resp(StatusCode::OK, &m.status()),
        (Method::GET, "/metrics") => {
            let mut r = Response::new(full(crate::metrics::render(&m).into_bytes()));
            r.headers_mut().insert("content-type", HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"));
            return r;
        }
        (_, "/unload") | (_, "/api/models/unload") => return unload(&m, None).await,
        (_, p) if p.starts_with("/api/models/unload/") => {
            return unload(&m, Some(&p["/api/models/unload/".len()..])).await;
        }
        (Method::GET, "/logs") => return logs_tail(&m, req.uri().query()),
        (Method::GET, p) if p == "/logs/stream" || p.starts_with("/logs/stream/") => {
            let id = p.strip_prefix("/logs/stream/").filter(|x| *x != "upstream" && *x != "proxy");
            return logs_stream(&m, id.map(|s| s.to_string()));
        }
        _ => {}
    }
    if let Some((id, wpath)) = routing::split_upstream(&path) {
        return upstream(m, req, peer, gone, id, wpath).await;
    }
    // Only a path that is /v1/... however it is read goes to a worker as an inference request.
    if method == Method::POST && path.starts_with("/v1/") && routing::canonical_path(&path).is_some_and(|c| c.starts_with("/v1/")) {
        return inference(m, req, peer, gone).await;
    }
    error(StatusCode::NOT_FOUND, "not_found_error", &format!("no route for {method} {path}"))
}

fn model_card(m: &Manager, id: &str, t: &Target) -> Option<Value> {
    let cfg = m.cfg();
    let e = cfg.model(&t.model)?;
    if !e.opts.on("listed") || !t.listed {
        return None;
    }
    let mut card = json!({ "id": id, "object": "model", "created": m.started_unix, "owned_by": "radiance" });
    if t.kind != IdKind::Model {
        card["parent"] = json!(t.model);
    }
    // A model's text is its [manager:NAME]'s; a route's its own (routes file).
    let (name, desc) = if t.kind == IdKind::Model {
        (e.opts.get("display-name"), e.opts.get("description"))
    } else {
        (t.name.as_str(), t.description.as_str())
    };
    if !name.is_empty() {
        card["name"] = json!(name);
    }
    if !desc.is_empty() {
        card["description"] = json!(desc);
    }
    // What the engine reported of itself (an alias or preset shows its model's).
    if let Some(len) = m.meta.lock().unwrap().get(&t.model).and_then(|x| x.get("context_length")).cloned() {
        card["context_length"] = len;
    }
    let (ci, co) = (e.opts.list("capabilities-in"), e.opts.list("capabilities-out"));
    if !ci.is_empty() || !co.is_empty() {
        card["capabilities"] = json!({ "in": ci, "out": co });
        card["architecture"] = json!({ "input_modalities": ci, "output_modalities": co });
    }
    Some(card)
}

fn models(m: &Manager, one: Option<&str>) -> Resp {
    let routes = m.routes();
    if let Some(id) = one {
        return match routes.resolve(id).and_then(|t| model_card(m, id, t)) {
            Some(c) => json_resp(StatusCode::OK, &c),
            None => error(StatusCode::NOT_FOUND, "not_found_error", &format!("no such model: {id}")),
        };
    }
    let data: Vec<Value> = routes.in_order().filter_map(|(id, t)| model_card(m, id, t)).collect();
    json_resp(StatusCode::OK, &json!({ "object": "list", "data": data }))
}

/// llama-swap's /running shape, for existing scripts.
fn running(m: &Manager) -> Resp {
    let mut out = Vec::new();
    for (k, w) in m.workers.read().unwrap().iter() {
        let i = w.inner.lock().unwrap();
        if i.state == State::Stopped {
            continue;
        }
        let state = match i.state {
            State::Ready => "ready",
            State::Starting => "starting",
            State::Stopping => "stopping",
            State::Stopped => "stopped",
        };
        out.push(json!({ "model": k, "state": state, "proxy": format!("http://127.0.0.1:{}", i.port),
                         "ttl": 0, "pid": i.pid }));
    }
    json_resp(StatusCode::OK, &json!({ "running": out }))
}

async fn unload(m: &Arc<Manager>, id: Option<&str>) -> Resp {
    let names: Vec<String> = match id {
        Some(id) => match m.routes().resolve(id) {
            Some(t) => vec![t.model.clone()],
            None => return error(StatusCode::NOT_FOUND, "not_found_error", &format!("no such model: {id}")),
        },
        None => m.workers.read().unwrap().keys().cloned().collect(),
    };
    let mut stopped = Vec::new();
    for n in names {
        if let Some(w) = m.worker(&n) {
            if w.state() != State::Stopped {
                m.stop(&w, "unload").await;
                stopped.push(n);
            }
        }
    }
    json_resp(StatusCode::OK, &json!({ "msg": "ok", "stopped": stopped }))
}

pub(crate) fn query_param(q: Option<&str>, k: &str) -> Option<String> {
    q?.split('&').find_map(|kv| {
        let (a, b) = kv.split_once('=').unwrap_or((kv, ""));
        (a == k).then(|| b.to_string())
    })
}

fn logs_tail(m: &Manager, q: Option<&str>) -> Resp {
    let model = query_param(q, "model");
    let n = query_param(q, "lines").and_then(|v| v.parse().ok()).unwrap_or(200usize);
    let mut s = String::new();
    for l in m.logs.tail(model.as_deref(), n) {
        s += &format!("[{}] {}\n", l.model, l.text);
    }
    text(StatusCode::OK, &s)
}

fn logs_stream(m: &Manager, model: Option<String>) -> Resp {
    let mut initial = String::new();
    for l in m.logs.tail(model.as_deref(), 100) {
        initial += &format!("[{}] {}\n", l.model, l.text);
    }
    let rx = m.logs.subscribe();
    let first = Some(Bytes::from(initial));
    let stream = futures_util::stream::unfold((rx, first, model), |(mut rx, first, model)| async move {
        if let Some(b) = first {
            return Some((Ok(Frame::data(b)), (rx, None, model)));
        }
        loop {
            match rx.recv().await {
                Ok(l) if model.as_deref().is_none_or(|x| x == &*l.model) => {
                    let b = Bytes::from(format!("[{}] {}\n", l.model, l.text));
                    return Some((Ok(Frame::data(b)), (rx, None, model)));
                }
                Ok(_) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => return None,
            }
        }
    });
    let mut r = Response::new(http_body_util::StreamBody::new(stream).boxed_unsync());
    r.headers_mut().insert("content-type", HeaderValue::from_static("text/plain; charset=utf-8"));
    r.headers_mut().insert("cache-control", HeaderValue::from_static("no-cache"));
    r
}

async fn control(m: &Arc<Manager>, path: &str, q: Option<&str>) -> Resp {
    let model = query_param(q, "model");
    let worker = |n: &Option<String>| n.as_deref().and_then(|n| m.routes().resolve(n).map(|t| t.model.clone())).and_then(|n| m.worker(&n));
    match path {
        "/manager/reload" => match m.reload().await {
            Ok(msg) => json_resp(StatusCode::OK, &json!({ "ok": true, "msg": msg })),
            Err(e) => error(StatusCode::UNPROCESSABLE_ENTITY, "invalid_request_error", &format!("reload refused: {e}")),
        },
        "/manager/restart" => {
            if model.is_some() && worker(&model).is_none() {
                return error(StatusCode::NOT_FOUND, "not_found_error", "no such model");
            }
            let only = worker(&model).map(|w| w.name.to_string());
            tokio::spawn(m.clone().rolling_restart(only));
            json_resp(StatusCode::ACCEPTED, &json!({ "ok": true, "msg": "rolling restart started" }))
        }
        "/manager/start" => match worker(&model) {
            Some(w) => match m.start_now(&w).await {
                Ok(()) => json_resp(StatusCode::OK, &json!({ "ok": true })),
                Err(e) => error(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable", &e),
            },
            None => error(StatusCode::NOT_FOUND, "not_found_error", "no such model (?model=)"),
        },
        "/manager/stop" => match worker(&model) {
            Some(w) => {
                m.stop(&w, "POST /manager/stop").await;
                json_resp(StatusCode::OK, &json!({ "ok": true }))
            }
            None => error(StatusCode::NOT_FOUND, "not_found_error", "no such model (?model=)"),
        },
        _ => error(StatusCode::NOT_FOUND, "not_found_error", "no such manager route"),
    }
}

pub(crate) async fn read_body(m: &Manager, req: Request<Incoming>) -> Result<(hyper::http::request::Parts, Bytes), Resp> {
    let max = (m.cfg().manager.int("max-body-mib") as usize) << 20;
    let (parts, body) = req.into_parts();
    match Limited::new(body, max).collect().await {
        Ok(b) => Ok((parts, b.to_bytes())),
        Err(e) => {
            if e.downcast_ref::<http_body_util::LengthLimitError>().is_some() {
                Err(error(StatusCode::PAYLOAD_TOO_LARGE, "invalid_request_error",
                          &format!("the body is over {} MiB (max-body-mib)", max >> 20)))
            } else {
                Err(error(StatusCode::BAD_REQUEST, "invalid_request_error", &format!("reading the body: {e}")))
            }
        }
    }
}

/// POST /v1/...: the model from the JSON body or the multipart form.
async fn inference(m: Arc<Manager>, req: Request<Incoming>, peer: SocketAddr, gone: Arc<Gone>) -> Resp {
    let (parts, body) = match read_body(&m, req).await {
        Ok(x) => x,
        Err(r) => return r,
    };
    inference_body(m, parts, body, peer, gone).await
}

/// The same routing, preset rewrite, admission and proxy used by native HTTP and MCP.
pub(crate) async fn inference_body(
    m: Arc<Manager>, parts: hyper::http::request::Parts, body: Bytes, peer: SocketAddr, gone: Arc<Gone>,
) -> Resp {
    let routes = m.routes();
    let look = |id: &str| routes.resolve(id).cloned();
    let ct = header(&parts.headers, "content-type").unwrap_or("").to_string();
    let (target, body) = if let Some(bnd) = routing::multipart_boundary(&ct) {
        let Some(id) = routing::multipart_field(&body, &bnd, "model") else {
            return error(StatusCode::BAD_REQUEST, "invalid_request_error", "the form has no model field");
        };
        let Some(t) = look(&id) else {
            return error(StatusCode::NOT_FOUND, "not_found_error", &format!("no such model: {id}"));
        };
        let mut sets = t.params.as_ref().map(routing::params_as_fields).unwrap_or_default();
        // The form's quality after the route's fields, as rewrite_json reads a JSON body's.
        let set = |default: bool| sets.iter().find(|(n, _, d)| n == "quality" && *d == default).map(|(_, v, _)| v.clone());
        let quality = set(false).or_else(|| routing::multipart_field(&body, &bnd, "quality")).or_else(|| set(true));
        let t = t.for_quality(quality.as_deref());
        if !sets.iter().any(|(name, _, default)| name == "model" && !default) {
            sets.retain(|(name, _, _)| name != "model");
            sets.insert(0, ("model".to_string(), t.model.clone(), false));
        }
        let Some(b) = routing::multipart_set(&body, &bnd, &sets) else {
            return error(StatusCode::BAD_REQUEST, "invalid_request_error", "a malformed multipart body");
        };
        (t, Bytes::from(b))
    } else {
        match routing::rewrite_json(&body, look) {
            JsonRoute::Routed { target, body, .. } => (target, Bytes::from(body)),
            JsonRoute::Unknown(id) => {
                return error(StatusCode::NOT_FOUND, "not_found_error", &format!("no such model: {id}"));
            }
            JsonRoute::NoModel => return error(StatusCode::BAD_REQUEST, "invalid_request_error", "the body names no model"),
            JsonRoute::NotJson => {
                return error(StatusCode::BAD_REQUEST, "invalid_request_error", "the body is neither a JSON object nor a multipart form")
            }
        }
    };
    let pq = parts.uri.path_and_query().map(|x| x.as_str().to_string()).unwrap_or_else(|| "/".into());
    proxy(m, &target.model, true, parts, pq, body, peer, gone).await
}

/// /upstream/{id}/{path}: to the worker as is; no preset.
async fn upstream(m: Arc<Manager>, req: Request<Incoming>, peer: SocketAddr, gone: Arc<Gone>, id: String, wpath: String) -> Resp {
    let Some(t) = m.routes().resolve(&id).cloned() else {
        return error(StatusCode::NOT_FOUND, "not_found_error", &format!("no such model: {id}"));
    };
    if routing::is_admin(&wpath) {
        return error(StatusCode::FORBIDDEN, "permission_error", "worker control endpoints are not proxied");
    }
    let allow_start = !routing::never_starts(&wpath);
    let q = req.uri().query().map(|q| format!("?{q}")).unwrap_or_default();
    let (parts, body) = match read_body(&m, req).await {
        Ok(x) => x,
        Err(r) => return r,
    };
    proxy(m, &t.model, allow_start, parts, format!("{wpath}{q}"), body, peer, gone).await
}

const HOP: &[&str] = &[
    "connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer", "upgrade",
    "proxy-authorization", "proxy-authenticate", "host", "content-length", "authorization", "x-api-key",
    "expect",
];

/// The body of a proxied response: the worker's, holding its lease and its connection. Dropped
/// when the client goes, which closes the worker's socket: the engine sees the cancellation.
struct Guarded {
    body: Incoming,
    _lease: Lease,
    _conn: HangupWatch,
}

impl Body for Guarded {
    type Data = Bytes;
    type Error = std::io::Error;
    fn poll_frame(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        Pin::new(&mut self.body).poll_frame(cx).map_err(std::io::Error::other)
    }
    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }
    fn size_hint(&self) -> hyper::body::SizeHint {
        self.body.size_hint()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn proxy(
    m: Arc<Manager>,
    model: &str,
    allow_start: bool,
    parts: hyper::http::request::Parts,
    path_and_query: String,
    body: Bytes,
    peer: SocketAddr,
    gone: Arc<Gone>,
) -> Resp {
    let cfg = m.cfg();
    let Some(w) = m.worker(model) else {
        return error(StatusCode::NOT_FOUND, "not_found_error", &format!("no such model: {model}"));
    };
    let lease = match m.acquire(&w, allow_start, &gone).await {
        Ok(l) => l,
        Err(Refusal::Busy(n)) => {
            m.logs.line(&w.name, &format!("[manager] 429: {n} requests in flight (the limit)"));
            return retry_after(
                error(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error",
                      &format!("{model} has {n} requests in flight, its limit")),
                cfg.manager.int("retry-after-429-s"),
            );
        }
        Err(Refusal::Unavailable(why)) => {
            m.logs.line(&w.name, &format!("[manager] 503: {why}"));
            return retry_after(error(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable", &why), cfg.manager.int("retry-after-s"));
        }
        Err(Refusal::NotRunning) => {
            return error(StatusCode::CONFLICT, "conflict_error", &format!("{model} is not running, and {path_and_query} does not start it"));
        }
        Err(Refusal::Gone) => return error(StatusCode::from_u16(499).unwrap(), "client_closed", "the client left"),
    };
    let port = lease.port;
    let stream = match tokio::net::TcpStream::connect(("127.0.0.1", port)).await {
        Ok(s) => s,
        Err(e) => return error(StatusCode::BAD_GATEWAY, "bad_gateway", &format!("{model}: connecting to the worker: {e}")),
    };
    let _ = stream.set_nodelay(true);
    let (mut tx, conn) = match hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(stream)).await {
        Ok(x) => x,
        Err(e) => return error(StatusCode::BAD_GATEWAY, "bad_gateway", &format!("{model}: {e}")),
    };
    let disconnected = gone.clone();
    let conn = HangupWatch(tokio::spawn(async move {
        tokio::select! { _ = conn => {}, _ = disconnected.wait() => {} }
    }));
    let mut b = Request::builder().method(parts.method.clone()).uri(&path_and_query);
    for (k, v) in parts.headers.iter() {
        if !HOP.contains(&k.as_str()) && k.as_str() != "x-forwarded-for" {
            b = b.header(k, v);
        }
    }
    let xff = match header(&parts.headers, "x-forwarded-for") {
        Some(prev) => format!("{prev}, {}", peer.ip()),
        None => peer.ip().to_string(),
    };
    if path_and_query != crate::protocol::ROUTE_IMAGE_EXPERIMENT {
        b = b.header("x-forwarded-for", xff);
    }
    let req = b
        .header("host", format!("127.0.0.1:{port}"))
        .header("connection", "close")
        .body(Full::new(body))
        .unwrap();
    let experiment_executable = if path_and_query == crate::protocol::ROUTE_IMAGE_EXPERIMENT {
        lease.pid.and_then(crate::experiments::provenance::WorkerExecutable::open)
    } else {
        None
    };
    let resp = tokio::select! {
        r = tx.send_request(req) => r,
        _ = gone.wait() => {
            conn.0.abort();
            m.logs.line(&w.name, "[manager] the client left before the reply: connection to the worker closed");
            return error(StatusCode::from_u16(499).unwrap(), "client_closed", "the client left");
        }
    };
    let resp = match resp {
        Ok(r) => r,
        Err(e) => {
            conn.0.abort();
            let st = w.inner.lock().unwrap().last_exit.clone();
            return error(StatusCode::BAD_GATEWAY, "bad_gateway",
                         &format!("{model}: the worker did not answer: {e}{}",
                                  st.map(|x| format!(" (last exit: code {:?} signal {:?})", x.code, x.signal)).unwrap_or_default()));
        }
    };
    let (rparts, rbody) = resp.into_parts();
    let mut out = Response::new(Guarded { body: rbody, _lease: lease, _conn: conn }.boxed_unsync());
    *out.status_mut() = rparts.status;
    if let Some(executable) = experiment_executable {
        out.extensions_mut().insert(executable);
    }
    for (k, v) in rparts.headers.iter() {
        if !["connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade"].contains(&k.as_str()) {
            out.headers_mut().append(k, v.clone());
        }
    }
    out.headers_mut().insert(HeaderName::from_static("x-radiance-worker"), HeaderValue::from_str(model).unwrap());
    out
}

#[cfg(test)]
mod connection_lifetime_tests {
    use super::*;
    use tokio::io::AsyncReadExt;

    #[tokio::test]
    async fn cancelled_http_connection_closes_its_hangup_duplicate() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut client = tokio::net::TcpStream::connect(listener.local_addr().unwrap()).await.unwrap();
        let (server, _) = listener.accept().await.unwrap();
        let watch = watch_hangup(server.as_raw_fd(), Arc::new(Gone::default())).unwrap();
        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
        let handler = tokio::spawn(async move {
            let (_server, _watch) = (server, watch);
            ready_tx.send(()).unwrap();
            std::future::pending::<()>().await;
        });
        ready_rx.await.unwrap();
        handler.abort();
        assert!(handler.await.unwrap_err().is_cancelled());
        let mut byte = [0];
        let n = tokio::time::timeout(Duration::from_secs(1), client.read(&mut byte)).await
            .expect("an orphaned hangup watcher kept the abandoned HTTP socket alive").unwrap();
        assert_eq!(n, 0);
    }
}
