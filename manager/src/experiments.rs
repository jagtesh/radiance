//! Manager-owned experiment sessions. The worker executes one bounded image job per
//! action and returns opaque continuation state. The manifest is the commit point.

use crate::experiment_assets as assets;
use crate::manager::{Gone, Manager};
use crate::server::{self, Resp};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use bytes::Bytes;
use http_body_util::{BodyExt, Limited};
use hyper::{body::Incoming, header::HeaderValue, Method, Request, Response, StatusCode};
use ring::{
    digest,
    rand::{SecureRandom, SystemRandom},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    net::SocketAddr,
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};
use tokio::sync::Mutex;

mod png_metadata;
mod provenance;
mod rebuild;
mod thumbnails;
mod workspaces;

use provenance::GenerationProvenance;

const ROOT: &str = "/v1/experiments";
const TEST_STORE_ROUTE: &str = "/test-store";
const TEST_RUN_HEADER: &str = "x-radiance-experiment-test-run";
const MAX_WORKER_REPLY: usize = 256 * 1024 * 1024;
const MAX_SAFE_SEED: u64 = (1 << 53) - 1;
const MANIFEST_VERSION: u32 = 1;

#[derive(Default)]
pub(crate) struct Locks {
    trees: [Mutex<()>; 32],
    workspaces: [Mutex<()>; 32],
}

impl Locks {
    fn for_tree(&self, id: &str) -> &Mutex<()> {
        Self::for_id(&self.trees, id)
    }

    fn for_workspace(&self, id: &str) -> &Mutex<()> {
        Self::for_id(&self.workspaces, id)
    }

    fn for_id<'a>(locks: &'a [Mutex<()>], id: &str) -> &'a Mutex<()> {
        let slot = id.bytes().fold(0usize, |slot, byte| {
            slot.wrapping_mul(31).wrapping_add(byte as usize)
        });
        &locks[slot % locks.len()]
    }
}

#[derive(Debug)]
struct Failure(StatusCode, &'static str, String);

impl Failure {
    fn invalid(msg: impl Into<String>) -> Self {
        Self(StatusCode::BAD_REQUEST, "invalid_request_error", msg.into())
    }
    fn conflict(msg: impl Into<String>) -> Self {
        Self(StatusCode::CONFLICT, "conflict_error", msg.into())
    }
    fn missing(msg: impl Into<String>) -> Self {
        Self(StatusCode::NOT_FOUND, "not_found_error", msg.into())
    }
    fn storage(err: impl std::fmt::Display) -> Self {
        Self(
            StatusCode::INTERNAL_SERVER_ERROR,
            "experiment_storage_error",
            err.to_string(),
        )
    }
    fn worker(msg: impl std::fmt::Display) -> Self {
        Self(
            StatusCode::BAD_GATEWAY,
            "experiment_worker_error",
            msg.to_string(),
        )
    }
    fn respond(self, revision: Option<&str>) -> Resp {
        server::json_resp(
            self.0,
            &json!({
                "error": { "message": self.2, "type": self.1, "code": self.0.as_u16(),
                           "revision": revision }
            }),
        )
    }
}

#[derive(Clone, Deserialize, Serialize)]
struct Settings {
    model: String,
    stack: Value,
    prompt: String,
    seed: u64,
    size: Option<String>,
    steps: Option<u32>,
    #[serde(
        default = "standard_opening_steps",
        skip_serializing_if = "is_standard_opening_steps"
    )]
    opening_steps: u32,
    assets: Value,
    // Separate the checkpoint's signature from the assets used at this step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    checkpoint_asset_identity: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    checkpoint_adapters: Option<Value>,
}

fn standard_opening_steps() -> u32 {
    2
}

fn is_standard_opening_steps(steps: &u32) -> bool {
    *steps == standard_opening_steps()
}

impl Settings {
    fn checkpoint_asset_identity(&self) -> Result<String, Failure> {
        match &self.checkpoint_asset_identity {
            Some(identity) => Ok(identity.clone()),
            None => Ok(sha256(
                &serde_json::to_vec(&self.assets).map_err(Failure::storage)?,
            )),
        }
    }

    fn adapters(&self) -> Value {
        Value::Array(
            self.assets["adapters"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|adapter| json!({"name": adapter["name"], "weight": adapter["weight"]}))
                .collect(),
        )
    }

    fn public(&self) -> Value {
        json!({"model":self.model, "stack":self.stack, "prompt":self.prompt, "seed":self.seed,
               "size":self.size, "steps":self.steps, "opening_steps":self.opening_steps,
               "adapters":self.adapters()})
    }

    fn matches_recipe(&self, other: &Self) -> bool {
        self.model == other.model
            && self.stack == other.stack
            && self.size == other.size
            && self.steps == other.steps
            && self.opening_steps == other.opening_steps
            && self.adapters() == other.adapters()
    }

    fn worker(&self) -> Value {
        let mut result = json!({
            "model":self.assets["model"], "prompt":self.prompt, "seed":self.seed,
            "loras":self.adapters()
        });
        if let Some(size) = &self.size {
            result["size"] = json!(size);
        }
        if let Some(steps) = self.steps {
            result["steps"] = json!(steps);
        }
        result
    }
}

#[derive(Deserialize, Serialize)]
struct Revision {
    id: String,
    parent: Option<String>,
    action: String,
    step: u32,
    total_steps: u32,
    settings: Settings,
    preview_kind: String,
    checkpoint_digest: String,
    #[serde(default)]
    tensor_digest: Option<String>,
    noise: Option<Value>,
    command: Option<Receipt>,
    #[serde(default)]
    timings: Option<Measurements>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provenance: Option<GenerationProvenance>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    warnings: Vec<GenerationWarning>,
}

#[derive(Deserialize, Serialize)]
struct GenerationWarning {
    code: String,
    message: String,
}

struct SavedBuild {
    build_files_changed: bool,
    engine_options_or_assets_changed: bool,
    provenance: Option<GenerationProvenance>,
}

impl SavedBuild {
    fn compare(manager: &Manager, selected: &Revision, current: &Value) -> Self {
        let previous = &selected.settings.assets;
        let (build_files_changed, model_assets_changed) =
            assets::pin_files_changed(manager, previous, current, selected.provenance.is_some());
        Self {
            build_files_changed,
            engine_options_or_assets_changed: model_assets_changed
                || previous["configuration"] != current["configuration"]
                || previous["adapters"] != current["adapters"],
            provenance: selected.provenance.clone(),
        }
    }

    fn warnings(&self, current: &GenerationProvenance) -> Vec<GenerationWarning> {
        let mut warnings = Vec::new();
        if self.build_files_changed
            || self.provenance.as_ref().is_some_and(|previous| {
                previous.manager_sha256 != current.manager_sha256
                    || previous.engine_sha256 != current.engine_sha256
            })
        {
            warnings.push(GenerationWarning {
                code: "build_changed".into(),
                message: "The Radiance build differs from the one that generated the selected revision. Results may differ.".into(),
            });
        }
        if self.engine_options_or_assets_changed {
            warnings.push(GenerationWarning {
                code: "engine_options_changed".into(),
                message: "Engine options or asset files differ from the selected revision. Results may differ.".into(),
            });
        }
        warnings
    }
}

#[derive(Deserialize, Serialize)]
struct Measurements {
    checkpoint_bytes: usize,
    checkpoint_read_ms: Option<f64>,
    #[serde(default)]
    checkpoint_write_ms: Option<f64>,
    artifact_save_ms: f64,
    worker_round_trip_ms: f64,
    worker_lane_ms: Option<f64>,
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

#[derive(Clone, Deserialize, Serialize)]
struct Receipt {
    key: String,
    fingerprint: String,
}

#[derive(Deserialize, Serialize)]
struct Tree {
    version: u32,
    id: String,
    locked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pinned_revision: Option<String>,
    source: Option<Source>,
    revisions: Vec<Revision>,
}

#[derive(Deserialize, Serialize)]
struct Source {
    tree: String,
    revision: String,
}

struct NodePosition {
    path: String,
    step: u32,
    children: usize,
    branches: usize,
}

impl Tree {
    fn head(&self) -> &Revision {
        self.revisions.last().expect("validated nonempty manifest")
    }

    fn pinned(&self) -> Option<&Revision> {
        if !self.locked {
            return None;
        }
        let id = self.pinned_revision.as_deref().or_else(|| {
            self.revisions
                .iter()
                .find(|revision| revision.action == "advance")
                .and_then(|revision| revision.parent.as_deref())
        });
        Some(
            id.and_then(|id| self.revisions.iter().find(|revision| revision.id == id))
                .unwrap_or_else(|| self.head()),
        )
    }

    fn valid_history(&self) -> bool {
        let mut ids = HashSet::new();
        for (index, revision) in self.revisions.iter().enumerate() {
            let valid_parent = match revision.parent.as_deref() {
                Some(parent) => ids.contains(parent),
                None => index == 0,
            };
            if !valid_parent || !valid_id(&revision.id) || !ids.insert(revision.id.as_str()) {
                return false;
            }
        }
        self.pinned_revision
            .as_deref()
            .is_none_or(|id| self.locked && ids.contains(id))
    }

    fn public(&self) -> Value {
        let topology = self.topology();
        let revisions: Vec<_> = self.revisions.iter().map(|revision| json!({
            "id": revision.id, "parent": revision.parent, "action": revision.action,
            "address": format!("{}@{}", topology[revision.id.as_str()].path, revision.step),
            "child_count": topology[revision.id.as_str()].children,
            "step": revision.step, "total_steps": revision.total_steps,
            "settings": revision.settings.public(),
            "preview": format!("{ROOT}/{}/artifacts/{}/preview.png", self.id, revision.id),
            "thumbnail": format!("{ROOT}/{}/artifacts/{}/thumbnail.png", self.id, revision.id),
            "preview_kind": revision.preview_kind, "checkpoint_digest": revision.checkpoint_digest,
            "tensor_digest": revision.tensor_digest,
            "provenance": revision.provenance,
            "warnings": revision.warnings,
            "artifacts": {
                "preview": {"media_type":"image/png",
                            "url":format!("{ROOT}/{}/artifacts/{}/preview.png", self.id, revision.id)},
                "thumbnail": {"media_type":"image/png",
                              "url":format!("{ROOT}/{}/artifacts/{}/thumbnail.png", self.id, revision.id)},
                "checkpoint": {"media_type":"application/octet-stream",
                               "url":format!("{ROOT}/{}/artifacts/{}/checkpoint.bin", self.id, revision.id)},
            },
            "schema_version":crate::protocol::EXPERIMENT_SCHEMA, "noise": revision.noise,
            "measurements":revision.timings,
        })).collect();
        json!({"id":self.id, "head":self.head().id, "locked":self.locked,
               "source":self.source, "revisions":revisions})
    }

    fn topology(&self) -> HashMap<&str, NodePosition> {
        let mut topology: HashMap<&str, NodePosition> = HashMap::new();
        for revision in &self.revisions {
            let mut path = "R".to_owned();
            if let Some(parent) = revision.parent.as_deref() {
                if let Some(parent) = topology.get_mut(parent) {
                    path.clone_from(&parent.path);
                    parent.children += 1;
                    if !matches!(revision.action.as_str(), "advance" | "continue") {
                        parent.branches += 1;
                        path = format!("{path}/{}{}", parent.step, sibling_label(parent.branches));
                    }
                }
            }
            topology.insert(
                revision.id.as_str(),
                NodePosition {
                    path,
                    step: revision.step,
                    children: 0,
                    branches: 0,
                },
            );
        }
        topology
    }

    fn replay(&self, receipt: &Receipt) -> Result<Option<&Revision>, Failure> {
        let prior = self
            .revisions
            .iter()
            .filter_map(|rev| rev.command.as_ref().map(|prior| (rev, prior)))
            .find(|(_, prior)| prior.key == receipt.key);
        match prior {
            Some((_, prior)) if prior.fingerprint != receipt.fingerprint => Err(Failure::conflict(
                "idempotency key was already used with another command",
            )),
            Some((revision, _)) => Ok(Some(revision)),
            None => Ok(None),
        }
    }
}

fn sibling_label(mut number: usize) -> String {
    let mut letters = Vec::new();
    while number > 0 {
        number -= 1;
        letters.push((b'a' + (number % 26) as u8) as char);
        number /= 26;
    }
    letters.into_iter().rev().collect()
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    expected_revision: Option<String>,
    idempotency_key: Option<String>,
    model: Option<String>,
    stack: Option<Value>,
    prompt: Option<String>,
    seed: Option<u64>,
    size: Option<String>,
    steps: Option<u32>,
    opening_steps: Option<u32>,
    noise: Option<Value>,
    from_tree: Option<String>,
    from_revision: Option<String>,
    #[serde(default)]
    rebuild: bool,
}

fn validate_size(size: &str) -> Result<(), Failure> {
    let positive_dimension = |value: &str| {
        !value.is_empty()
            && value.bytes().all(|byte| byte.is_ascii_digit())
            && value.parse::<i32>().is_ok_and(|pixels| pixels > 0)
    };
    // The worker enforces each model's grid and latent token budget.
    if size == "auto"
        || size
            .split_once('x')
            .is_some_and(|(width, height)| positive_dimension(width) && positive_dimension(height))
    {
        Ok(())
    } else {
        Err(Failure::invalid("size must be WxH or auto"))
    }
}

impl Input {
    fn settings(self, old: Option<&Settings>, locked: bool) -> Result<(Settings, bool), Failure> {
        let model = self
            .model
            .or_else(|| old.map(|s| s.model.clone()))
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| Failure::invalid("model is required"))?;
        let prompt = self
            .prompt
            .or_else(|| old.map(|s| s.prompt.clone()))
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| Failure::invalid("prompt is required"))?;
        let seed = self
            .seed
            .or_else(|| old.map(|s| s.seed))
            .filter(|s| *s <= MAX_SAFE_SEED)
            .ok_or_else(|| Failure::invalid("seed must be an integer between 0 and 2^53 − 1"))?;
        let stack = self
            .stack
            .or_else(|| old.map(|s| s.stack.clone()))
            .unwrap_or(json!("default"));
        if let Some(size) = &self.size {
            validate_size(size)?;
        }
        let size = self.size.or_else(|| old.and_then(|s| s.size.clone()));
        let steps = self.steps.or_else(|| old.and_then(|s| s.steps));
        if steps == Some(0) {
            return Err(Failure::invalid("steps must be positive"));
        }
        let opening_steps = self
            .opening_steps
            .or_else(|| old.map(|s| s.opening_steps))
            .unwrap_or_else(standard_opening_steps);
        if !matches!(opening_steps, 2 | 5 | 6) {
            return Err(Failure::invalid("opening_steps must be 2, 5, or 6"));
        }
        let repin = old.is_none_or(|s| model != s.model || stack != s.stack);
        if locked && repin {
            return Err(Failure::conflict(
                "this tree has a pinned model and LoRA stack",
            ));
        }
        if locked
            && old.is_some_and(|s| {
                size != s.size || steps != s.steps || opening_steps != s.opening_steps
            })
        {
            return Err(Failure::conflict(
                "this tree has a fixed image size and schedule",
            ));
        }
        Ok((
            Settings {
                model,
                stack,
                prompt,
                seed,
                size,
                steps,
                opening_steps,
                assets: old.map(|s| s.assets.clone()).unwrap_or_default(),
                checkpoint_asset_identity: None,
                checkpoint_adapters: None,
            },
            repin,
        ))
    }
}

pub(crate) fn matches(path: &str) -> bool {
    path == ROOT
        || path
            .strip_prefix(ROOT)
            .is_some_and(|suffix| suffix.starts_with('/'))
}

pub(crate) fn ui(path: &str) -> Option<Resp> {
    if matches!(path, ROOT | "/v1/experiments/") {
        let mut response = Response::new(server::full(""));
        *response.status_mut() = StatusCode::TEMPORARY_REDIRECT;
        response
            .headers_mut()
            .insert("location", HeaderValue::from_static("/v1/experiments/ui"));
        return Some(response);
    }
    let (data, mime) = match path {
        "/v1/experiments/ui" | "/v1/experiments/ui/" => (
            include_str!("../assets/experiments/index.html"),
            "text/html; charset=utf-8",
        ),
        "/v1/experiments/ui/app.js" => (
            include_str!("../assets/experiments/app.js"),
            "text/javascript; charset=utf-8",
        ),
        "/v1/experiments/ui/styles.css" => (
            include_str!("../assets/experiments/styles.css"),
            "text/css; charset=utf-8",
        ),
        "/v1/experiments/ui/canvas.js" => (
            include_str!("../assets/experiments/canvas.js"),
            "text/javascript; charset=utf-8",
        ),
        "/v1/experiments/ui/edge-notes.js" => (
            include_str!("../assets/experiments/edge-notes.js"),
            "text/javascript; charset=utf-8",
        ),
        "/v1/experiments/ui/canvas-layout.js" => (
            include_str!("../assets/experiments/canvas-layout.js"),
            "text/javascript; charset=utf-8",
        ),
        "/v1/experiments/ui/workspace.js" => (
            include_str!("../assets/experiments/workspace.js"),
            "text/javascript; charset=utf-8",
        ),
        "/v1/experiments/ui/canvas.css" => (
            include_str!("../assets/experiments/canvas.css"),
            "text/css; charset=utf-8",
        ),
        _ => return None,
    };
    Some(content(Bytes::from_static(data.as_bytes()), mime))
}

fn content(data: Bytes, mime: &'static str) -> Resp {
    let mut response = Response::new(server::full(data));
    response
        .headers_mut()
        .insert("content-type", HeaderValue::from_static(mime));
    response.headers_mut().insert(
        "x-content-type-options",
        HeaderValue::from_static("nosniff"),
    );
    response
}

fn valid_id(value: &str) -> bool {
    value.len() == 32
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn qualification_store<'a>(
    root: &Path,
    headers: &'a hyper::HeaderMap,
    peer: SocketAddr,
) -> Result<(PathBuf, &'a str), Failure> {
    if !server::loopback(&peer) {
        return Err(Failure(
            StatusCode::FORBIDDEN,
            "permission_error",
            "the experiment test store is loopback only".into(),
        ));
    }
    let mut values = headers.get_all(TEST_RUN_HEADER).iter();
    let id = values
        .next()
        .and_then(|value| value.to_str().ok())
        .filter(|id| valid_id(id) && values.next().is_none())
        .ok_or_else(|| Failure::invalid("expected one 32-digit lowercase hexadecimal test run ID"))?;
    let test_runs = root.join(".test-runs");
    let test_run = test_runs.join(id);
    for path in [&test_runs, &test_run] {
        match fs::symlink_metadata(path) {
            Ok(info) if info.is_dir() => {}
            Ok(_) => return Err(Failure::missing("no such experiment test store")),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return Err(Failure::missing("no such experiment test store"));
            }
            Err(err) => return Err(Failure::storage(err)),
        }
    }
    Ok((test_run, id))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn random_id() -> Result<String, Failure> {
    let mut bytes = [0u8; 16];
    SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| Failure::storage("generating an experiment ID"))?;
    Ok(hex(&bytes))
}

fn sha256(bytes: &[u8]) -> String {
    hex(digest::digest(&digest::SHA256, bytes).as_ref())
}

fn dir(path: &Path) -> io::Result<()> {
    if path.is_dir() {
        return Ok(());
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        dir(parent)?;
        match fs::DirBuilder::new().mode(0o700).create(path) {
            Ok(()) => sync_dir(parent),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists && path.is_dir() => Ok(()),
            Err(err) => Err(err),
        }
    } else {
        fs::DirBuilder::new().mode(0o700).create(path)
    }
}

fn write_new(path: &Path, data: &[u8]) -> io::Result<()> {
    let mut out = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(path)?;
    out.write_all(data)?;
    out.sync_all()
}

fn sync_dir(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

fn read_tree(root: &Path, id: &str) -> Result<Tree, Failure> {
    if !valid_id(id) {
        return Err(Failure::missing("no such experiment tree"));
    }
    let data = fs::read(root.join(id).join("tree.json")).map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            Failure::missing("no such experiment tree")
        } else {
            Failure::storage(err)
        }
    })?;
    let tree: Tree = serde_json::from_slice(&data).map_err(Failure::storage)?;
    if tree.version != MANIFEST_VERSION
        || tree.id != id
        || tree.revisions.is_empty()
        || !tree.valid_history()
    {
        return Err(Failure::storage(
            "invalid or incompatible experiment manifest",
        ));
    }
    Ok(tree)
}

fn save_tree(tree_dir: &Path, tree: &Tree) -> Result<(), Failure> {
    let data = serde_json::to_vec(tree).map_err(Failure::storage)?;
    write_manifest(tree_dir, "tree.json", &data)
}

fn write_manifest(folder: &Path, name: &str, data: &[u8]) -> Result<(), Failure> {
    let temp = folder.join(format!(".{name}-{}", random_id()?));
    let result = write_new(&temp, data)
        .and_then(|_| fs::rename(&temp, folder.join(name)))
        .and_then(|_| sync_dir(folder));
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result.map_err(Failure::storage)
}

struct StagedCheckpoint {
    dir: PathBuf,
}

impl StagedCheckpoint {
    fn new(root: &Path) -> Result<Self, Failure> {
        dir(root).map_err(Failure::storage)?;
        let path = std::path::absolute(root.join(format!(".job-{}", random_id()?)))
            .map_err(Failure::storage)?;
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .map_err(Failure::storage)?;
        let stage = Self { dir: path };
        sync_dir(root).map_err(Failure::storage)?;
        Ok(stage)
    }

    fn path(&self) -> PathBuf {
        self.dir.join("checkpoint.bin")
    }

    fn digest(&self) -> Result<(usize, String), Failure> {
        let mut file = File::open(self.path()).map_err(Failure::storage)?;
        let file_len = file.metadata().map_err(Failure::storage)?.len();
        if file_len == 0 || file_len > MAX_WORKER_REPLY as u64 {
            return Err(Failure::worker(
                "worker returned an invalid checkpoint size",
            ));
        }
        let mut hash = digest::Context::new(&digest::SHA256);
        let mut buffer = [0; 64 * 1024];
        let mut bytes = 0;
        loop {
            let read = file.read(&mut buffer).map_err(Failure::storage)?;
            if read == 0 {
                break;
            }
            bytes += read;
            hash.update(&buffer[..read]);
        }
        if bytes as u64 != file_len {
            return Err(Failure::storage(
                "checkpoint size changed during verification",
            ));
        }
        Ok((bytes, hex(hash.finish().as_ref())))
    }
}

impl Drop for StagedCheckpoint {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.path());
        let _ = fs::remove_dir(&self.dir);
    }
}

fn save_artifacts(
    tree_dir: &Path,
    id: &str,
    preview: &[u8],
    stage: &StagedCheckpoint,
) -> Result<(), Failure> {
    let path = tree_dir.join(id);
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&path)
        .map_err(Failure::storage)?;
    let result = (|| {
        write_new(&path.join("preview.png"), preview)?;
        fs::rename(stage.path(), path.join("checkpoint.bin"))?;
        sync_dir(&path)?;
        sync_dir(tree_dir)
    })();
    result.map_err(|err| {
        let _ = fs::remove_file(path.join("preview.png"));
        let _ = fs::remove_file(path.join("checkpoint.bin"));
        let _ = fs::remove_dir(&path);
        Failure::storage(err)
    })
}

async fn read_checkpoint(tree_dir: &Path, revision: &Revision) -> Result<String, Failure> {
    let data = tokio::fs::read(tree_dir.join(&revision.id).join("checkpoint.bin"))
        .await
        .map_err(Failure::storage)?;
    if sha256(&data) != revision.checkpoint_digest {
        return Err(Failure::storage(
            "the selected checkpoint failed SHA-256 verification",
        ));
    }
    Ok(STANDARD.encode(data))
}

#[derive(Deserialize)]
struct Boundary {
    schema_version: u32,
    step: u32,
    steps: u32,
    seed: Option<u64>,
    preview_kind: Option<String>,
    preview_content_type: String,
    checkpoint_content_type: Option<String>,
    preview_b64: String,
    mask_b64: Option<String>,
    noise: Option<Value>,
    tensor_digest: Option<String>,
    tensor_digests: Option<Vec<String>>,
    lane_ms: Option<f64>,
    checkpoint_write_ms: Option<f64>,
    #[serde(skip)]
    round_trip_ms: f64,
    #[serde(skip)]
    checkpoint_read_ms: Option<f64>,
}

fn decode_png(encoded: &str) -> Result<Vec<u8>, Failure> {
    let data = STANDARD.decode(encoded).map_err(Failure::worker)?;
    let invalid = || Failure::worker("worker returned an incomplete or invalid PNG artifact");
    let mut chunks = data.strip_prefix(b"\x89PNG\r\n\x1a\n").ok_or_else(invalid)?;
    let mut header = false;
    let mut pixels = false;
    while chunks.len() >= 12 {
        let length = u32::from_be_bytes(chunks[..4].try_into().unwrap()) as usize;
        if length > chunks.len() - 12 { return Err(invalid()); }
        let kind = &chunks[4..8];
        if !header && kind != b"IHDR" { return Err(invalid()); }
        match kind {
            b"IHDR" if !header && length == 13 => header = true,
            b"IHDR" => return Err(invalid()),
            b"IDAT" => pixels |= length > 0,
            b"IEND" if pixels && length == 0 && chunks.len() == 12 => return Ok(data),
            b"IEND" => return Err(invalid()),
            _ => {}
        }
        chunks = &chunks[length + 12..];
    }
    Err(invalid())
}

fn refresh_saved_build(
    manager: &Manager,
    selected: &Revision,
    settings: &mut Settings,
    resume: bool,
) -> Result<SavedBuild, Failure> {
    let previous = &selected.settings;
    if assets::verify(manager, &previous.assets).is_err() {
        settings.assets = assets::resolve_compatible(
            manager,
            &settings.model,
            previous.adapters(),
            &previous.assets,
        )
        .map_err(Failure::conflict)?;
    }
    settings.checkpoint_asset_identity = if resume {
        if settings.assets == previous.assets {
            previous.checkpoint_asset_identity.clone()
        } else {
            Some(previous.checkpoint_asset_identity()?)
        }
    } else {
        None
    };
    settings.checkpoint_adapters = if resume {
        let checkpoint_adapters = previous
            .checkpoint_adapters
            .as_ref()
            .unwrap_or(&previous.assets["adapters"]);
        (checkpoint_adapters != &settings.assets["adapters"]).then(|| checkpoint_adapters.clone())
    } else {
        None
    };
    Ok(SavedBuild::compare(manager, selected, &settings.assets))
}

async fn worker_job(
    manager: Arc<Manager>,
    peer: SocketAddr,
    settings: &Settings,
    action: &str,
    checkpoint: Option<String>,
    noise: Option<Value>,
    stage: Option<&StagedCheckpoint>,
) -> Result<Boundary, Failure> {
    let model = settings.assets["model"]
        .as_str()
        .ok_or_else(|| Failure::storage("experiment assets have no worker model"))?;
    let (parts, _) = Request::post(crate::protocol::ROUTE_IMAGE_EXPERIMENT)
        .header("content-type", "application/json")
        .body(())
        .unwrap()
        .into_parts();
    let mut request = json!({
        "action":action, "schema_version":crate::protocol::EXPERIMENT_SCHEMA,
        "settings":settings.worker(),
        "pinned_adapters":settings.assets["adapters"],
        "asset_identity":settings.checkpoint_asset_identity()?
    });
    if !is_standard_opening_steps(&settings.opening_steps) {
        request["opening_steps"] = json!(settings.opening_steps);
    }
    if let Some(checkpoint) = checkpoint {
        request["checkpoint_b64"] = json!(checkpoint);
        if let Some(adapters) = &settings.checkpoint_adapters {
            request["checkpoint_adapters"] = adapters.clone();
        }
    }
    if let Some(stage) = stage {
        request["checkpoint_stage_path"] = json!(stage.path());
    }
    if let Some(noise) = noise {
        request["noise"] = noise;
    }
    let body = Bytes::from(serde_json::to_vec(&request).map_err(Failure::storage)?);
    drop(request);
    let started = Instant::now();
    let response = server::proxy(
        manager,
        model,
        true,
        parts,
        crate::protocol::ROUTE_IMAGE_EXPERIMENT.into(),
        body,
        peer,
        Arc::new(Gone::default()),
    )
    .await;
    let status = response.status();
    let body = Limited::new(response.into_body(), MAX_WORKER_REPLY)
        .collect()
        .await
        .map_err(Failure::worker)?
        .to_bytes();
    if !status.is_success() {
        let value: Value = serde_json::from_slice(&body).unwrap_or_default();
        let why = value["error"]["message"]
            .as_str()
            .or_else(|| value["error"].as_str())
            .unwrap_or("experiment worker job failed");
        return Err(Failure(status, "experiment_worker_error", why.into()));
    }
    let round_trip_ms = elapsed_ms(started);
    let mut boundary: Boundary = serde_json::from_slice(&body).map_err(Failure::worker)?;
    boundary.round_trip_ms = round_trip_ms;
    if boundary.schema_version != crate::protocol::EXPERIMENT_SCHEMA
        || boundary.preview_content_type != "image/png"
        || boundary.steps == 0
    {
        return Err(Failure::worker(
            "incompatible experiment boundary returned by worker",
        ));
    }
    Ok(boundary)
}

fn validate_boundary(boundary: &Boundary, settings: &Settings) -> Result<&'static str, Failure> {
    let expected_kind = match boundary.step {
        0 => "initial_noise",
        step if step == boundary.steps => "final",
        step if step > boundary.steps => "refined_image",
        _ => "clean_estimate",
    };
    if boundary.preview_kind.as_deref() != Some(expected_kind)
        || boundary.seed != Some(settings.seed)
        || boundary.checkpoint_content_type.as_deref() != Some("application/octet-stream")
        || boundary
            .tensor_digest
            .as_deref()
            .is_none_or(|d| !valid_tensor_digest(d))
    {
        return Err(Failure::worker(
            "worker returned incompatible experiment artifacts",
        ));
    }
    Ok(expected_kind)
}

async fn publish(
    engine_binary: PathBuf,
    root: PathBuf,
    mut tree: Tree,
    parent: Option<String>,
    action: String,
    settings: Settings,
    receipt: Option<Receipt>,
    boundary: Boundary,
    stage: StagedCheckpoint,
    saved_build: Option<SavedBuild>,
) -> Result<Tree, Failure> {
    let expected_kind = validate_boundary(&boundary, &settings)?;
    let revision = random_id()?;
    tokio::task::spawn_blocking(move || {
        let mut preview = decode_png(&boundary.preview_b64)?;
        let provenance = GenerationProvenance::capture(&engine_binary, &settings.assets)?;
        let warnings = saved_build.map_or_else(Vec::new, |build| build.warnings(&provenance));
        png_metadata::insert(
            &mut preview,
            &provenance.generated_at,
            &provenance.manager_sha256,
            &provenance.engine_sha256,
        )?;
        let tree_dir = root.join(&tree.id);
        dir(&tree_dir).map_err(Failure::storage)?;
        let (checkpoint_bytes, digest) = stage.digest()?;
        let save_started = Instant::now();
        save_artifacts(&tree_dir, &revision, &preview, &stage)?;
        let timings = Measurements {
            checkpoint_bytes,
            checkpoint_read_ms: boundary.checkpoint_read_ms,
            checkpoint_write_ms: boundary.checkpoint_write_ms,
            artifact_save_ms: elapsed_ms(save_started),
            worker_round_trip_ms: boundary.round_trip_ms,
            worker_lane_ms: boundary.lane_ms,
        };
        tree.revisions.push(Revision {
            id: revision,
            parent,
            action,
            step: boundary.step,
            total_steps: boundary.steps,
            settings,
            preview_kind: expected_kind.into(),
            checkpoint_digest: digest,
            tensor_digest: boundary.tensor_digest,
            noise: boundary.noise,
            command: receipt,
            timings: Some(timings),
            provenance: Some(provenance),
            warnings,
        });
        save_tree(&tree_dir, &tree)?;
        Ok(tree)
    })
    .await
    .map_err(Failure::storage)?
}

fn receipt(input: &Input, body: &Value, action: &str) -> Result<Option<Receipt>, Failure> {
    input
        .idempotency_key
        .as_ref()
        .map(|key| {
            if key.is_empty() || key.len() > 256 {
                return Err(Failure::invalid("idempotency_key must contain 1–256 bytes"));
            }
            let canonical = serde_json::to_vec(&json!([action, canonicalize(body)]))
                .map_err(Failure::storage)?;
            Ok(Receipt {
                key: key.clone(),
                fingerprint: sha256(&canonical),
            })
        })
        .transpose()
}

fn canonicalize(value: &Value) -> Value {
    match value {
        Value::Object(entries) => {
            let sorted: std::collections::BTreeMap<_, _> = entries
                .iter()
                .map(|(k, v)| (k.clone(), canonicalize(v)))
                .collect();
            Value::Object(sorted.into_iter().collect())
        }
        Value::Array(values) => Value::Array(values.iter().map(canonicalize).collect()),
        v => v.clone(),
    }
}

async fn create(
    manager: Arc<Manager>,
    peer: SocketAddr,
    root: PathBuf,
    input: Input,
    receipt: Option<Receipt>,
    namespace: Option<&str>,
) -> Result<Tree, Failure> {
    if input.expected_revision.is_some()
        || (!input.rebuild && input.noise.is_some())
        || (input.from_revision.is_some() && input.from_tree.is_none())
        || (input.rebuild && input.from_revision.is_none())
    {
        return Err(Failure::invalid(
            "invalid fields for creating an experiment tree",
        ));
    }
    let receipt = receipt.ok_or_else(|| Failure::invalid("idempotency_key is required"))?;
    // Use a manager-local secret so knowledge of a creation key alone cannot reveal the tree ID.
    let secret = store_secret(&manager, &root).await?;
    let id = creation_id(&secret, namespace, &receipt.key);
    let _guard = manager.experiments.for_tree(&id).lock().await;
    match read_tree(&root, &id) {
        Ok(tree) => {
            if tree.replay(&receipt)?.is_some() {
                return Ok(tree);
            }
            return Err(Failure::conflict("experiment creation ID collision"));
        }
        Err(err) if err.0 != StatusCode::NOT_FOUND => return Err(err),
        Err(_) => {}
    }
    let (source_tree, source) = match input.from_tree.as_deref() {
        Some(tree_id) => {
            let tree = read_tree(&root, tree_id)?;
            let revision = input.from_revision.as_deref().unwrap_or(&tree.head().id);
            if !tree.revisions.iter().any(|r| r.id == revision) {
                return Err(Failure::missing("no such source revision"));
            }
            let source = Source {
                tree: tree_id.to_owned(),
                revision: revision.to_owned(),
            };
            (Some(tree), Some(source))
        }
        None => (None, None),
    };
    let old = source_tree
        .as_ref()
        .zip(source.as_ref())
        .and_then(|(tree, source)| {
            tree.revisions
                .iter()
                .find(|r| r.id == source.revision)
        });
    if input.rebuild {
        return rebuild::run(
            manager.clone(),
            peer,
            &root,
            id,
            input,
            receipt,
            source_tree.expect("rebuild requires a source tree"),
            source.expect("rebuild requires a source revision"),
        )
        .await;
    }
    let (mut settings, _) = input.settings(old.map(|r| &r.settings), false)?;
    settings.assets =
        assets::resolve(&manager, &settings.model, &settings.stack).map_err(Failure::invalid)?;
    let saved_build = old
        .filter(|revision| settings.matches_recipe(&revision.settings))
        .map(|revision| SavedBuild::compare(&manager, revision, &settings.assets));
    let stage = StagedCheckpoint::new(&root)?;
    let boundary = worker_job(
        manager.clone(),
        peer,
        &settings,
        "initial",
        None,
        None,
        Some(&stage),
    )
    .await?;
    assets::verify(&manager, &settings.assets).map_err(Failure::conflict)?;
    if boundary.step != 0 {
        return Err(Failure::worker("initial job did not return step zero"));
    }
    let tree = Tree {
        version: MANIFEST_VERSION,
        id,
        locked: false,
        pinned_revision: None,
        source,
        revisions: Vec::new(),
    };
    publish(
        manager.binary.clone(),
        root,
        tree,
        None,
        "create".into(),
        settings,
        Some(receipt),
        boundary,
        stage,
        saved_build,
    )
    .await
}

fn creation_id(secret: &[u8], namespace: Option<&str>, key: &str) -> String {
    use ring::hmac::{sign, Key, HMAC_SHA256};
    let mut signer = Key::new(HMAC_SHA256, secret);
    if let Some(namespace) = namespace {
        signer = Key::new(HMAC_SHA256, sign(&signer, namespace.as_bytes()).as_ref());
    }
    hex(&sign(&signer, key.as_bytes()).as_ref()[..16])
}

async fn store_secret(manager: &Manager, root: &Path) -> Result<Vec<u8>, Failure> {
    let _guard = manager.experiments.for_tree("secret").lock().await;
    let path = root.join(".create-key");
    match fs::read(&path) {
        Ok(seed) if seed.len() == 32 => return Ok(seed),
        Ok(_) => return Err(Failure::storage("invalid experiment store key")),
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(Failure::storage(err)),
    }
    let mut seed = vec![0; 32];
    SystemRandom::new()
        .fill(&mut seed)
        .map_err(|_| Failure::storage("generating experiment store key"))?;
    dir(root).map_err(Failure::storage)?;
    let temp = root.join(format!(".create-key-{}", random_id()?));
    write_new(&temp, &seed)
        .and_then(|_| fs::rename(&temp, path))
        .and_then(|_| sync_dir(root))
        .map_err(Failure::storage)?;
    Ok(seed)
}

async fn mutate(
    manager: Arc<Manager>,
    peer: SocketAddr,
    root: PathBuf,
    id: &str,
    action: &str,
    mut input: Input,
    receipt: Option<Receipt>,
) -> Result<Tree, Failure> {
    let receipt = receipt.ok_or_else(|| Failure::invalid("idempotency_key is required"))?;
    if input.from_tree.is_some() || input.from_revision.is_some() || input.rebuild {
        return Err(Failure::invalid(
            "source fields are only allowed when creating a new tree",
        ));
    }
    let _guard = manager.experiments.for_tree(id).lock().await;
    let mut tree = read_tree(&root, id)?;
    if tree.replay(&receipt)?.is_some() {
        return Ok(tree);
    }
    let selected = input
        .expected_revision
        .take()
        .ok_or_else(|| Failure::invalid("expected_revision is required"))?;
    let historical = matches!(action, "continue" | "fork" | "fork-restart");
    if !historical && tree.head().id != selected {
        return Err(Failure::conflict(format!(
            "stale revision {selected}. The current revision is {}",
            tree.head().id
        )));
    }
    let current = tree
        .revisions
        .iter()
        .find(|rev| rev.id == selected)
        .ok_or_else(|| Failure::missing("no such selected revision"))?;
    if action == "continue"
        && tree.revisions.iter().any(|revision| {
            revision.parent.as_deref() == Some(selected.as_str())
                && matches!(revision.action.as_str(), "advance" | "continue")
        })
    {
        return Err(Failure::conflict("this branch already has a continuation"));
    }
    if let Some(pinned) = tree.pinned() {
        if !current.settings.matches_recipe(&pinned.settings) {
            return Err(Failure::conflict(
                "the selected checkpoint predates the pinned model, LoRA stack, size or schedule",
            ));
        }
    } else if historical && current.id != tree.head().id {
        return Err(Failure::conflict(
            "historical actions require a tree with a pinned model and LoRA stack",
        ));
    }
    let advance = matches!(action, "advance" | "continue" | "fork");
    if action == "edit" && (tree.locked || current.step != 0) {
        return Err(Failure::conflict(
            "seed screen edits require an unlocked tree at step zero",
        ));
    }
    let noise = input.noise.take();
    if noise.is_some() && !advance {
        return Err(Failure::invalid(
            "noise may only be applied during an advance",
        ));
    }
    let (mut settings, repin) = input.settings(Some(&current.settings), tree.locked)?;
    if advance
        && (repin
            || settings.size != current.settings.size
            || settings.steps != current.settings.steps
            || settings.opening_steps != current.settings.opening_steps)
    {
        return Err(Failure::conflict(
            "edit the seed screen before advancing with a different model, stack, size or schedule",
        ));
    }
    if advance && current.step == 0 && settings.seed != current.settings.seed {
        return Err(Failure::conflict(
            "regenerate the step-zero preview before advancing with a different seed",
        ));
    }
    let saved_build = if repin {
        settings.assets = assets::resolve(&manager, &settings.model, &settings.stack)
            .map_err(Failure::invalid)?;
        None
    } else {
        Some(refresh_saved_build(&manager, current, &mut settings, advance)?)
    };
    let expected_step = if advance {
        current
            .step
            .checked_add(1)
            .ok_or_else(|| Failure::conflict("step count overflow"))?
    } else {
        0
    };
    let total = current.total_steps;
    let worker_action = if advance { "advance" } else { "initial" };
    let tree_dir = root.join(id);
    let (checkpoint, read_ms) = if advance {
        let started = Instant::now();
        let checkpoint = read_checkpoint(&tree_dir, current).await?;
        (Some(checkpoint), Some(elapsed_ms(started)))
    } else {
        (None, None)
    };
    if advance && !tree.locked {
        tree.locked = true;
        tree.pinned_revision = Some(selected.clone());
        // The first ordinary advance freezes the seed screen at acceptance.
        // A different build commits the lock only if it consumes the checkpoint.
        if settings.assets == current.settings.assets {
            save_tree(&tree_dir, &tree)?;
        }
    }
    let stage = StagedCheckpoint::new(&root)?;
    let mut boundary = worker_job(
        manager.clone(),
        peer,
        &settings,
        worker_action,
        checkpoint,
        noise,
        Some(&stage),
    )
    .await?;
    assets::verify(&manager, &settings.assets).map_err(Failure::conflict)?;
    boundary.checkpoint_read_ms = read_ms;
    if boundary.step != expected_step || ((advance || tree.locked) && boundary.steps != total) {
        return Err(Failure::worker(
            "worker returned an unexpected step or schedule length",
        ));
    }
    publish(
        manager.binary.clone(),
        root,
        tree,
        Some(selected),
        action.to_owned(),
        settings,
        Some(receipt),
        boundary,
        stage,
        saved_build,
    )
    .await
}

async fn noise_preview(
    manager: Arc<Manager>,
    peer: SocketAddr,
    root: &Path,
    id: &str,
    input: Input,
) -> Result<Value, Failure> {
    if input.model.is_some()
        || input.stack.is_some()
        || input.prompt.is_some()
        || input.seed.is_some()
        || input.size.is_some()
        || input.steps.is_some()
        || input.opening_steps.is_some()
        || input.from_tree.is_some()
        || input.from_revision.is_some()
        || input.rebuild
    {
        return Err(Failure::invalid(
            "noise preview accepts an expected revision and noise settings",
        ));
    }
    let tree = read_tree(root, id)?;
    let selected = input
        .expected_revision
        .as_deref()
        .ok_or_else(|| Failure::invalid("expected_revision is required"))?;
    let rev = tree
        .revisions
        .iter()
        .find(|rev| rev.id == selected)
        .ok_or_else(|| Failure::missing("no such selected revision"))?;
    let noise = input
        .noise
        .ok_or_else(|| Failure::invalid("noise settings are required"))?;
    let mut settings = rev.settings.clone();
    let build = refresh_saved_build(&manager, rev, &mut settings, true)?;
    let checkpoint = read_checkpoint(&root.join(id), rev).await?;
    let result = worker_job(
        manager.clone(),
        peer,
        &settings,
        "noise_preview",
        Some(checkpoint),
        Some(noise),
        None,
    )
    .await?;
    assets::verify(&manager, &settings.assets).map_err(Failure::conflict)?;
    if result.step != rev.step || result.steps != rev.total_steps {
        return Err(Failure::worker(
            "worker returned noise for the wrong boundary",
        ));
    }
    let provenance = GenerationProvenance::capture(&manager.binary, &settings.assets)?;
    let warnings = build.warnings(&provenance);
    let mask = result
        .mask_b64
        .ok_or_else(|| Failure::worker("worker returned no noise mask"))?;
    decode_png(&result.preview_b64)?;
    decode_png(&mask)?;
    Ok(
        json!({"step":result.step, "steps":result.steps, "noise":result.noise,
              "preview_b64":result.preview_b64, "mask_b64":mask, "warnings":warnings,
              "schema_version":result.schema_version, "preview_content_type":result.preview_content_type}),
    )
}

fn valid_tensor_digest(value: &str) -> bool {
    !value.is_empty() && value.len() <= 256 && value.bytes().all(|byte| byte.is_ascii_graphic())
}

async fn reference(
    manager: Arc<Manager>,
    peer: SocketAddr,
    root: &Path,
    id: &str,
    input: Input,
) -> Result<Value, Failure> {
    if input.model.is_some()
        || input.stack.is_some()
        || input.prompt.is_some()
        || input.seed.is_some()
        || input.size.is_some()
        || input.steps.is_some()
        || input.opening_steps.is_some()
        || input.from_tree.is_some()
        || input.from_revision.is_some()
        || input.noise.is_some()
        || input.rebuild
    {
        return Err(Failure::invalid(
            "a reference run accepts only an expected revision",
        ));
    }
    let selected = input
        .expected_revision
        .ok_or_else(|| Failure::invalid("expected_revision is required"))?;
    let tree = read_tree(root, id)?;
    let revision = tree
        .revisions
        .iter()
        .find(|r| r.id == selected)
        .ok_or_else(|| Failure::missing("no such reference revision"))?;
    assets::verify(&manager, &revision.settings.assets).map_err(Failure::conflict)?;
    let result = worker_job(
        manager.clone(),
        peer,
        &revision.settings,
        "reference",
        None,
        None,
        None,
    )
    .await?;
    assets::verify(&manager, &revision.settings.assets).map_err(Failure::conflict)?;
    let digests = result
        .tensor_digests
        .ok_or_else(|| Failure::worker("worker returned no reference digests"))?;
    if result.step != result.steps
        || result.steps != revision.total_steps
        || result.preview_kind.as_deref() != Some("final")
        || digests.len() != result.steps as usize
        || !digests.iter().all(|d| valid_tensor_digest(d))
    {
        return Err(Failure::worker(
            "worker returned an incompatible uninterrupted reference",
        ));
    }
    decode_png(&result.preview_b64)?;
    Ok(json!({
        "schema_version":result.schema_version, "step":result.step, "steps":result.steps,
        "preview_content_type":result.preview_content_type, "tensor_digests":digests,
        "final_preview_b64":result.preview_b64, "worker_round_trip_ms":result.round_trip_ms,
        "worker_lane_ms":result.lane_ms,
    }))
}

async fn artifact(root: &Path, id: &str, revision: &str, artifact: &str) -> Result<Resp, Failure> {
    let mime = match artifact {
        "preview.png" | "thumbnail.png" => "image/png",
        "checkpoint.bin" => "application/octet-stream",
        _ => return Err(Failure::missing("no such artifact")),
    };
    let tree = read_tree(root, id)?;
    let record = tree
        .revisions
        .iter()
        .find(|r| r.id == revision)
        .ok_or_else(|| Failure::missing("no such revision"))?;
    let folder = root.join(id).join(revision);
    if artifact == "thumbnail.png" {
        let png = thumbnails::get(folder, record.provenance.clone()).await?;
        return Ok(content(png, mime));
    }
    let path = folder.join(artifact);
    let bytes = tokio::fs::read(path).await.map_err(Failure::storage)?;
    if artifact == "checkpoint.bin" && sha256(&bytes) != record.checkpoint_digest {
        return Err(Failure::storage(
            "the selected checkpoint failed SHA-256 verification",
        ));
    }
    Ok(content(Bytes::from(bytes), mime))
}

enum Command {
    Create,
    Mutate { id: String, action: String },
    Workspace(workspaces::Action),
}

impl Command {
    async fn run(
        self,
        manager: Arc<Manager>,
        peer: SocketAddr,
        root: PathBuf,
        input: Input,
        body: Value,
    ) -> Resp {
        let revision = input.expected_revision.clone();
        let command_key = input.idempotency_key.clone();
        let result = match self {
            Self::Create => match receipt(&input, &body, "create") {
                Ok(receipt) => create(manager, peer, root, input, receipt, None).await,
                Err(err) => Err(err),
            },
            Self::Mutate { id, action } if action == "reference" => {
                return match reference(manager, peer, &root, &id, input).await {
                    Ok(result) => server::json_resp(StatusCode::OK, &result),
                    Err(err) => err.respond(revision.as_deref()),
                };
            }
            Self::Mutate { id, action } if action == "noise-preview" => {
                return match noise_preview(manager, peer, &root, &id, input).await {
                    Ok(proposal) => server::json_resp(StatusCode::OK, &proposal),
                    Err(err) => err.respond(revision.as_deref()),
                };
            }
            Self::Mutate { id, action } => match receipt(&input, &body, &action) {
                Ok(receipt) => mutate(manager, peer, root, &id, &action, input, receipt).await,
                Err(err) => Err(err),
            },
            Self::Workspace(_) => unreachable!("workspace commands use their own fields"),
        };
        match result {
            Ok(tree) => {
                let mut value = tree.public();
                if let Some(revision) = tree.revisions.iter().find(|revision| {
                    revision
                        .command
                        .as_ref()
                        .is_some_and(|receipt| Some(&receipt.key) == command_key.as_ref())
                }) {
                    value["command_revision"] = json!(revision.id);
                }
                server::json_resp(StatusCode::OK, &value)
            }
            Err(err) => err.respond(revision.as_deref()),
        }
    }
}

pub(crate) async fn handle(
    manager: Arc<Manager>,
    request: Request<Incoming>,
    path: &str,
    peer: SocketAddr,
) -> Resp {
    let Some(root) = manager.cfg().path_opt("experiment-store") else {
        return Failure::missing("the experiment interface is disabled").respond(None);
    };
    let Some(mut suffix) = path.strip_prefix(ROOT) else {
        return Failure::missing("no such experiment route").respond(None);
    };
    let root = if let Some(test_suffix) = suffix
        .strip_prefix(TEST_STORE_ROUTE)
        .filter(|tail| tail.is_empty() || tail.starts_with('/'))
    {
        let (test_root, id) = match qualification_store(&root, request.headers(), peer) {
            Ok(selection) => selection,
            Err(err) => return err.respond(None),
        };
        if request.method() == Method::GET && test_suffix.is_empty() {
            return server::json_resp(StatusCode::OK, &json!({"test_run": id}));
        }
        suffix = test_suffix;
        test_root
    } else {
        if request.headers().contains_key(TEST_RUN_HEADER) {
            return Failure::invalid("the experiment test run header requires the test-store route")
                .respond(None);
        }
        root
    };
    let tail: Vec<_> = suffix
        .strip_prefix('/')
        .filter(|p| !p.is_empty())
        .map(|path| path.split('/').collect())
        .unwrap_or_default();

    let command = match (request.method(), tail.as_slice()) {
        (&Method::GET, ["options"]) => {
            let catalog_manager = manager.clone();
            return match tokio::task::spawn_blocking(move || assets::catalog(&catalog_manager))
                .await
            {
                Ok(Ok(options)) => server::json_resp(StatusCode::OK, &options),
                Ok(Err(err)) => Failure::storage(err).respond(None),
                Err(err) => Failure::storage(err).respond(None),
            };
        }
        (&Method::GET, ["workspaces"]) => {
            return match tokio::task::spawn_blocking(move || workspaces::list(&root)).await {
                Ok(Ok(value)) => server::json_resp(StatusCode::OK, &value),
                Ok(Err(err)) => err.respond(None),
                Err(err) => Failure::storage(err).respond(None),
            };
        }
        (&Method::GET, ["workspaces", id]) => {
            return match workspaces::get(&root, id) {
                Ok(workspace) => server::json_resp(StatusCode::OK, &workspace),
                Err(err) => err.respond(None),
            };
        }
        (&Method::GET, [id]) => {
            return match read_tree(&root, id) {
                Ok(tree) => server::json_resp(StatusCode::OK, &tree.public()),
                Err(err) => err.respond(None),
            };
        }
        (&Method::GET, [id, "artifacts", rev, name]) => {
            return match artifact(&root, id, rev, name).await {
                Ok(response) => response,
                Err(err) => err.respond(Some(rev)),
            };
        }
        (&Method::POST, []) => Command::Create,
        (&Method::POST, ["workspaces"]) => Command::Workspace(workspaces::Action::Create),
        (&Method::POST, ["workspaces", id, "name"]) if valid_id(id) => {
            Command::Workspace(workspaces::Action::Rename {
                workspace: (*id).into(),
            })
        }
        (&Method::POST, ["workspaces", id, "trees"]) if valid_id(id) => {
            Command::Workspace(workspaces::Action::Attach {
                workspace: (*id).into(),
            })
        }
        (&Method::POST, ["workspaces", id, "trees", tree, "placement"])
            if valid_id(id) && valid_id(tree) =>
        {
            Command::Workspace(workspaces::Action::Place {
                workspace: (*id).into(),
                tree: (*tree).into(),
            })
        }
        (
            &Method::POST,
            [id, action @ ("edit" | "advance" | "continue" | "fork" | "restart" | "fork-restart"
            | "noise-preview" | "reference")],
        ) if valid_id(id) => Command::Mutate {
            id: (*id).into(),
            action: (*action).into(),
        },
        _ => return Failure::missing("no such experiment route").respond(None),
    };
    let (_, raw_body) = match server::read_body(&manager, request).await {
        Ok(body) => body,
        Err(response) => return response,
    };
    let body: Value = match serde_json::from_slice(&raw_body) {
        Ok(body @ Value::Object(_)) => body,
        _ => return Failure::invalid("expected an experiment JSON object").respond(None),
    };
    if let Command::Workspace(action) = command {
        return match tokio::spawn(action.run(manager, peer, root, body)).await {
            Ok(Ok(workspace)) => server::json_resp(StatusCode::OK, &workspace),
            Ok(Err(err)) => err.respond(None),
            Err(err) => Failure::storage(err).respond(None),
        };
    }
    let input = match serde_json::from_value::<Input>(body.clone()) {
        Ok(input) => input,
        Err(err) => return Failure::invalid(err.to_string()).respond(None),
    };
    let expected = input.expected_revision.clone();
    // Once accepted, a command can finish and publish after the HTTP client disconnects.
    match tokio::spawn(command.run(manager, peer, root, input, body)).await {
        Ok(response) => response,
        Err(err) => Failure::storage(err).respond(expected.as_deref()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branch_sibling_labels_extend_in_creation_order() {
        assert_eq!(sibling_label(1), "a");
        assert_eq!(sibling_label(26), "z");
        assert_eq!(sibling_label(27), "aa");
        assert_eq!(sibling_label(52), "az");
        assert_eq!(sibling_label(53), "ba");
        assert_eq!(sibling_label(703), "aaa");
    }

    #[test]
    fn resolution_is_inherited_and_locked_for_continuation() {
        let input = |size: Option<&str>| Input {
            model: Some("krea2".into()),
            prompt: Some("An image".into()),
            seed: Some(1),
            size: size.map(str::to_owned),
            ..Input::default()
        };
        let (default, _) = input(None).settings(None, false).unwrap();
        assert!(default.worker().get("size").is_none());
        assert!(default.public()["size"].is_null());

        for size in ["2048x2048", "1536x2048", "2048x1536"] {
            let (created, _) = input(Some(size)).settings(None, false).unwrap();
            assert_eq!(created.public()["size"], size);
            let resumed: Settings =
                serde_json::from_value(serde_json::to_value(created).unwrap()).unwrap();
            let (continued, _) = input(None).settings(Some(&resumed), true).unwrap();
            assert_eq!(continued.worker()["size"], size);
            assert!(matches!(
                input(Some("auto")).settings(Some(&resumed), true),
                Err(Failure(StatusCode::CONFLICT, _, _))
            ));
            let (copied, _) = input(Some("auto")).settings(Some(&resumed), false).unwrap();
            assert_eq!(copied.worker()["size"], "auto");
        }
    }

    #[test]
    fn resolution_rejects_invalid_dimension_strings() {
        for size in ["", "0x2048", "2048x-1", "2048X2048", "1x2x3", "2147483648x1"] {
            assert!(matches!(
                validate_size(size),
                Err(Failure(StatusCode::BAD_REQUEST, _, _))
            ));
        }
    }
}
