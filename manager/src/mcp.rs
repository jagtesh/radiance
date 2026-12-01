//! MCP transport hosted by the manager. No loopback HTTP client, second router, or subprocess.
use crate::{
    manager::{Gone, Manager},
    routing,
    server::{self, Resp},
};
use bytes::Bytes;
use http_body_util::{BodyExt, Limited};
use hyper::{body::Incoming, Method, Request, StatusCode};
use radiance_mcp::{self as mcp, Catalog, Model, Settings};
use serde_json::{json, Value};
use std::{net::SocketAddr, sync::Arc, time::Duration};

pub(crate) fn settings(m: &Manager) -> Settings {
    let cfg = m.cfg();
    Settings {
        store: cfg.path_opt("mcp-store").unwrap(),
        public_url: cfg.manager.get("mcp-public-url").to_string(),
        wait: Duration::from_secs(cfg.manager.int("mcp-wait-seconds") as u64),
        max_request_bytes: cfg.manager.int("max-body-mib") as usize * 1024 * 1024,
    }
}

pub(crate) fn catalog(m: &Manager) -> Catalog {
    let cfg = m.cfg();
    let routes = m.routes();
    let mut models = vec![];
    for (id, target) in routes.in_order() {
        let Some(model) = cfg.model(&target.model) else {
            continue;
        };
        if !model.opts.on("listed") || !target.listed {
            continue;
        }
        let output = model.opts.list("capabilities-out");
        if !output.iter().any(|s| s == "image") {
            continue;
        }
        let input = model.opts.list("capabilities-in");
        let description = if !target.description.is_empty() {
            target.description.clone()
        } else if target.kind == routing::IdKind::Preset {
            format!(
                "{}; preset {}",
                model.opts.get("description"),
                target
                    .params
                    .as_ref()
                    .unwrap()
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        } else {
            model.opts.get("description").to_string()
        };
        models.push(Model {
            id: id.clone(),
            description,
            generate: !target.is_image_edit_preset(),
            edit: input.iter().any(|s| s == "image"),
            reference_layout: model.opts.on("image-reference-layout"),
            high_quality: target.high_quality.is_some(),
        });
    }
    Catalog {
        models,
        default_image: cfg.manager.get("mcp-default-image").into(),
        default_edit: cfg.manager.get("mcp-default-edit").into(),
    }
}
fn hdr<'a>(req: &'a Request<Incoming>, key: &str) -> Option<&'a str> {
    req.headers().get(key).and_then(|v| v.to_str().ok())
}
fn rpc(status: StatusCode, v: Value) -> Resp {
    server::json_resp(status, &v)
}
fn fail(status: StatusCode, message: &str) -> Resp {
    rpc(status, mcp::rpc_error(&Value::Null, -32600, message))
}

pub async fn handle(m: Arc<Manager>, req: Request<Incoming>, peer: SocketAddr) -> Resp {
    let cfg = m.cfg();
    if !cfg.manager.on("mcp") {
        return server::error(StatusCode::NOT_FOUND, "not_found_error", "MCP is disabled");
    }
    let opts = settings(&m);
    if !origin_allowed(req.headers(), &opts) {
        return fail(
            StatusCode::FORBIDDEN,
            "Origin is not the configured mcp-public-url",
        );
    }
    let path = req.uri().path().to_string();
    let method = req.method().clone();
    if method == Method::PUT {
        if let Some(token) = path
            .strip_prefix("/mcp/uploads/")
            .filter(|s| mcp::valid_id(s))
        {
            let _permit = match m.mcp.upload_permit(token).await {
                Ok(p) => p,
                Err(e) => return fail(StatusCode::BAD_REQUEST, &e),
            };
            let body = match Limited::new(req.into_body(), mcp::IMAGE_LIMIT)
                .collect()
                .await
            {
                Ok(b) => b.to_bytes(),
                Err(_) => {
                    return fail(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "Upload exceeds 100 MiB or could not be read",
                    )
                }
            };
            return match m.mcp.upload(&opts, token, &body).await {
                Ok(v) => rpc(StatusCode::OK, v),
                Err(e) => fail(StatusCode::BAD_REQUEST, &e),
            };
        }
    }
    if method == Method::GET || method == Method::HEAD {
        if let Some(reference) = path
            .strip_prefix("/mcp/media/")
            .filter(|s| mcp::valid_ref(s))
        {
            return match mcp::read_media(&opts.store, reference).await {
                Ok(data) => {
                    let mime = match mcp::image_mime(&data) {
                        Ok(m) => m,
                        Err(e) => return fail(StatusCode::NOT_FOUND, &e),
                    };
                    let len = data.len();
                    let mut r = hyper::Response::new(server::full(if method == Method::HEAD {
                        Vec::new()
                    } else {
                        data
                    }));
                    for (k, v) in [
                        ("content-type", mime.to_string()),
                        ("content-length", len.to_string()),
                        ("x-content-type-options", "nosniff".into()),
                        ("referrer-policy", "no-referrer".into()),
                        ("cache-control", "private, max-age=3600".into()),
                    ] {
                        r.headers_mut().insert(
                            hyper::header::HeaderName::from_bytes(k.as_bytes()).unwrap(),
                            v.parse().unwrap(),
                        );
                    }
                    r
                }
                Err(e) => fail(StatusCode::NOT_FOUND, &e),
            };
        }
    }
    if !routing::authorized(
        &cfg.api_keys,
        hdr(&req, "authorization"),
        hdr(&req, "x-api-key"),
    ) {
        let mut r = server::error(
            StatusCode::UNAUTHORIZED,
            "authentication_error",
            "a valid API key is required",
        );
        r.headers_mut()
            .insert("www-authenticate", "Bearer".parse().unwrap());
        return r;
    }
    if path != "/mcp" {
        return fail(StatusCode::NOT_FOUND, "Unknown MCP path");
    }
    if method != Method::POST {
        let mut r = fail(
            StatusCode::METHOD_NOT_ALLOWED,
            "Use POST; this stateless MCP endpoint does not open an SSE stream",
        );
        r.headers_mut().insert("allow", "POST".parse().unwrap());
        return r;
    }
    if let Some(version) = hdr(&req, "mcp-protocol-version") {
        if !mcp::SUPPORTED_PROTOCOLS.contains(&version) {
            return fail(StatusCode::BAD_REQUEST, "Unsupported MCP-Protocol-Version");
        }
    }
    if !hdr(&req, "content-type").is_some_and(|s| {
        s.split(';')
            .next()
            .unwrap_or("")
            .trim()
            .eq_ignore_ascii_case("application/json")
    }) {
        return fail(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Content-Type must be application/json",
        );
    }
    let (_, body) = match server::read_body(&m, req).await {
        Ok(v) => v,
        Err(r) => return r,
    };
    let message: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => {
            return rpc(
                StatusCode::BAD_REQUEST,
                mcp::rpc_error(&Value::Null, -32700, "Invalid JSON"),
            )
        }
    };
    let id = message.get("id").cloned().unwrap_or(Value::Null);
    if !message.is_object()
        || message["jsonrpc"] != "2.0"
        || (message.get("id").is_some()
            && !id.is_string()
            && id.as_i64().is_none()
            && id.as_u64().is_none())
    {
        return fail(StatusCode::BAD_REQUEST, "Expected a JSON-RPC 2.0 message");
    }
    // Responses to server requests and notifications require 202 and no body. No notifications
    // can execute tools. We make no server requests; accept responses without acting on them.
    let Some(method) = message["method"].as_str() else {
        if message.get("id").is_some()
            && (message.get("result").is_some() || message.get("error").is_some())
        {
            return accepted();
        }
        return fail(StatusCode::BAD_REQUEST, "Expected a method");
    };
    if message.get("id").is_none() {
        return if method.starts_with("notifications/") {
            accepted()
        } else {
            fail(StatusCode::BAD_REQUEST, "Requests require an id")
        };
    }
    let params = message.get("params").cloned().unwrap_or_else(|| json!({}));
    if !params.is_object() {
        return rpc(
            StatusCode::OK,
            mcp::rpc_error(&id, -32602, "params must be an object"),
        );
    }
    let result = match method {
        "initialize" => mcp::initialize(&params),
        "ping" => json!({}),
        "tools/list" => {
            if params.get("cursor").is_some() {
                return rpc(
                    StatusCode::OK,
                    mcp::rpc_error(&id, -32602, "This tool list has no pagination cursor"),
                );
            }
            catalog(&m).tools()
        }
        "tools/call" => match call_tool(&m, &params, opts, peer).await {
            Ok(result) => result,
            Err(message) => return rpc(StatusCode::OK, mcp::rpc_error(&id, -32602, message)),
        },
        _ => {
            return rpc(
                StatusCode::OK,
                mcp::rpc_error(&id, -32601, "Method not found"),
            )
        }
    };
    rpc(
        StatusCode::OK,
        json!({"jsonrpc":"2.0","id":id,"result":result}),
    )
}
pub(crate) fn origin_allowed(headers: &hyper::HeaderMap, opts: &Settings) -> bool {
    // Never trust Host or forwarded headers to decide whether a browser origin is allowed.
    headers.get("origin").is_none_or(|origin| {
        !opts.public_url.is_empty()
            && origin.to_str().ok() == Some(opts.public_url.trim_end_matches('/'))
    })
}

pub(crate) async fn call_tool(
    m: &Arc<Manager>,
    params: &Value,
    opts: Settings,
    peer: SocketAddr,
) -> Result<Value, &'static str> {
    let name = params["name"].as_str().ok_or("name must be a string")?;
    if !matches!(
        name,
        "generate_image" | "edit_image" | "get_generation" | "upload_image"
    ) {
        return Err("Unknown tool; use generate_image, edit_image, upload_image or get_generation");
    }
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let fields = args.as_object().ok_or("arguments must be an object")?;
    if name == "upload_image" && !fields.is_empty() {
        return Err("upload_image takes no arguments");
    }
    let host = m.clone();
    let result = m.mcp.call(name, args, catalog(m), opts, move |input| async move {
        let req = Request::builder()
            .method(Method::POST)
            .uri(input.path)
            .header("content-type", "application/json")
            .body(())
            .unwrap();
        let (parts, _) = req.into_parts();
        // The job lives across a dropped MCP connection. Only its durable retry key can
        // resubmit/recover it; the socket watcher must not cancel its worker lease.
        let body = input.body.to_string();
        if body.len() > host.cfg().manager.int("max-body-mib") as usize * 1024 * 1024 {
            return mcp::BackendResponse {
                status: 413,
                retry_after: None,
                body: json!({"error": {"message": "MCP request exceeds max-body-mib"}}).to_string().into_bytes(),
            };
        }
        // quality "high" travels as this call's flag, never in the body: only the MCP tools pick a
        // model's high-quality worker.
        let response = server::inference_body(host, parts, Bytes::from(body), peer, Arc::new(Gone::default()), input.high_quality).await;
        let status = response.status().as_u16();
        let retry_after = response.headers().get("retry-after").and_then(|h| h.to_str().ok()).map(str::to_owned);
        let body = match Limited::new(response.into_body(), mcp::RESPONSE_LIMIT).collect().await {
            Ok(bytes) => bytes.to_bytes().to_vec(),
            Err(error) => return mcp::BackendResponse {
                status: 502,
                retry_after: None,
                body: json!({"error": {"message": format!("Worker response failed or exceeded 128 MiB: {error}")}})
                    .to_string().into_bytes(),
            },
        };
        mcp::BackendResponse { status, retry_after, body }
    }).await;
    Ok(result)
}
fn accepted() -> Resp {
    let mut r = hyper::Response::new(server::full(""));
    *r.status_mut() = StatusCode::ACCEPTED;
    r
}
