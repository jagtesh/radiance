//! A detail stack belongs to one finished revision. Immutable samples retain the
//! exact lower-layer inputs used to make them, even after later stack changes.

use super::{
    detail_pixels::{self, Composite, Rect},
    *,
};

const FORMAT: u32 = 1;
const STEP_BUDGET: u32 = 12;
const PREVIEW_LIMIT: usize = 32;
const SCRATCH_LIMIT: usize = 16;
const CANVAS_LIMIT: usize = 4;

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Selection {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    mask_b64: Option<String>,
}

impl Selection {
    fn rect(&self) -> Rect {
        Rect {
            x: self.x,
            y: self.y,
            width: self.width,
            height: self.height,
        }
    }

    fn alpha(&self, canvas: (u32, u32)) -> Result<Vec<u8>, Failure> {
        let png = self
            .mask_b64
            .as_deref()
            .map(|encoded| {
                STANDARD
                    .decode(encoded)
                    .map_err(|_| Failure::invalid("selection mask must be PNG base64"))
            })
            .transpose()?;
        detail_pixels::alpha_mask(canvas, self.rect(), png.as_deref())
    }
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
struct InputSnapshot {
    selection: Selection,
    lower: Vec<String>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Sample {
    id: String,
    input: InputSnapshot,
    step: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    provenance: Option<GenerationProvenance>,
}

#[derive(Clone, Serialize, Deserialize)]
struct Preview {
    id: String,
    sample: String,
    version: u64,
    layer_id: Option<String>,
    evaluations: u32,
    proposed: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct Layer {
    id: String,
    visible: bool,
    name: String,
    sample: String,
}

#[derive(Serialize, Deserialize)]
struct Applied {
    receipt: Receipt,
    layer_id: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct State {
    format: u32,
    version: u64,
    canvas: Option<String>,
    recent_canvases: Vec<String>,
    layers: Vec<Layer>,
    samples: Vec<Sample>,
    previews: Vec<Preview>,
    commands: Vec<Applied>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            format: FORMAT,
            version: 0,
            canvas: None,
            recent_canvases: Vec::new(),
            layers: Vec::new(),
            samples: Vec::new(),
            previews: Vec::new(),
            commands: Vec::new(),
        }
    }
}

impl State {
    fn sample(&self, id: &str) -> Result<&Sample, Failure> {
        self.samples
            .iter()
            .find(|sample| sample.id == id)
            .ok_or_else(|| Failure::storage("missing detail sample"))
    }

    fn index(&self, id: &str) -> Result<usize, Failure> {
        self.layers
            .iter()
            .position(|layer| layer.id == id)
            .ok_or_else(|| Failure::missing("no such detail layer"))
    }

    fn lower(&self, index: usize) -> Vec<String> {
        self.layers[..index]
            .iter()
            .filter(|layer| layer.visible)
            .map(|layer| layer.sample.clone())
            .collect()
    }

    fn prune(&mut self) {
        let remove = self.previews.len().saturating_sub(PREVIEW_LIMIT);
        self.previews.drain(..remove);
        let mut keep: HashSet<String> = self
            .layers
            .iter()
            .map(|layer| layer.sample.clone())
            .collect();
        for preview in &self.previews {
            keep.insert(preview.sample.clone());
            keep.extend(preview.proposed.iter().cloned());
        }
        keep.extend(
            self.samples
                .iter()
                .rev()
                .take(SCRATCH_LIMIT)
                .map(|sample| sample.id.clone()),
        );
        for sample in self.samples.iter().rev() {
            if keep.contains(&sample.id) {
                keep.extend(sample.input.lower.iter().cloned());
            }
        }
        self.samples.retain(|sample| keep.contains(&sample.id));
    }

    fn validate(&self) -> bool {
        let mut samples = HashSet::new();
        let samples_ok = self.samples.iter().all(|sample| {
            valid_id(&sample.id)
                && sample
                    .input
                    .lower
                    .iter()
                    .all(|id| samples.contains(id.as_str()))
                && samples.insert(sample.id.as_str())
        });
        let mut previews = HashSet::new();
        let previews_ok = self.previews.iter().all(|preview| {
            valid_id(&preview.id)
                && samples.contains(preview.sample.as_str())
                && preview
                    .proposed
                    .iter()
                    .all(|id| samples.contains(id.as_str()))
                && previews.insert(preview.id.as_str())
        });
        let mut layers = HashSet::new();
        let layers_ok = self.layers.iter().all(|layer| {
            valid_id(&layer.id)
                && samples.contains(layer.sample.as_str())
                && layers.insert(layer.id.as_str())
        });
        self.format == FORMAT
            && samples_ok
            && layers_ok
            && previews_ok
            && self.canvas.as_deref().is_none_or(valid_id)
            && self.recent_canvases.iter().all(|id| valid_id(id))
    }
}

pub(super) fn eligible(revision: &Revision) -> bool {
    matches!(revision.preview_kind.as_str(), "final" | "refined_image")
}

struct Store {
    folder: PathBuf,
    baseline: String,
    url: String,
}

impl Store {
    fn new(root: &Path, tree: &str, revision: &str, prefix: &str) -> Self {
        Self {
            folder: root.join(tree).join(revision).join("detail"),
            baseline: format!("{prefix}/{tree}/artifacts/{revision}/preview.png"),
            url: format!("{prefix}/{tree}/detail/{revision}"),
        }
    }

    fn read(&self) -> Result<State, Failure> {
        let bytes = match fs::read(self.folder.join("state.json")) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(State::default()),
            Err(err) => return Err(Failure::storage(err)),
        };
        let state: State = serde_json::from_slice(&bytes).map_err(Failure::storage)?;
        if !state.validate() {
            return Err(Failure::storage(
                "invalid or incompatible detail stack manifest",
            ));
        }
        Ok(state)
    }

    fn save(&self, state: &mut State) -> Result<(), Failure> {
        state.prune();
        write_manifest(
            &self.folder,
            "state.json",
            &serde_json::to_vec(state).map_err(Failure::storage)?,
        )?;
        let keep: HashSet<_> = state
            .samples
            .iter()
            .map(|sample| sample.id.as_str())
            .chain(state.recent_canvases.iter().map(String::as_str))
            .chain(state.canvas.as_deref())
            .collect();
        if let Ok(entries) = fs::read_dir(&self.folder) {
            for entry in entries.flatten() {
                if entry
                    .file_name()
                    .to_str()
                    .is_some_and(|id| valid_id(id) && !keep.contains(id))
                {
                    let _ = fs::remove_dir_all(entry.path());
                }
            }
        }
        Ok(())
    }

    fn path(&self, id: &str, name: &str) -> PathBuf {
        self.folder.join(id).join(name)
    }

    fn artifact_url(&self, id: &str, name: &str) -> String {
        format!("{}/artifacts/{id}/{name}", self.url)
    }

    fn canvas_url(&self, state: &State) -> String {
        state.canvas.as_ref().map_or_else(
            || self.baseline.clone(),
            |id| self.artifact_url(id, "canvas.png"),
        )
    }

    fn thumbnail_url(&self, state: &State) -> Option<String> {
        state
            .canvas
            .as_deref()
            .map(|id| self.artifact_url(id, "thumbnail.png"))
    }

    fn source(&self) -> Result<Vec<u8>, Failure> {
        fs::read(self.folder.with_file_name("preview.png")).map_err(Failure::storage)
    }

    fn render<'a>(
        &self,
        state: &State,
        ids: impl IntoIterator<Item = &'a str>,
    ) -> Result<Vec<u8>, Failure> {
        let source = self.source()?;
        let mut ids = ids.into_iter().peekable();
        if ids.peek().is_none() {
            return Ok(source);
        }
        let mut image = Composite::from_png(&source)?;
        for id in ids {
            let sample = state.sample(id)?;
            let patch = fs::read(self.path(id, "patch.png")).map_err(Failure::storage)?;
            image.place(sample.input.selection.rect(), &patch)?;
        }
        image.png()
    }

    fn publish(
        &self,
        id: &str,
        artifacts: &[(&str, &[u8])],
        stage: Option<&StagedCheckpoint>,
    ) -> Result<(), Failure> {
        dir(&self.folder).map_err(Failure::storage)?;
        let destination = self.folder.join(id);
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&destination)
            .map_err(Failure::storage)?;
        let result = (|| {
            for (name, bytes) in artifacts {
                write_new(&destination.join(name), bytes)?;
            }
            if let Some(stage) = stage {
                let state = stage.path();
                File::open(&state)?.sync_all()?;
                fs::rename(state, destination.join("checkpoint.bin"))?;
            }
            sync_dir(&destination)?;
            sync_dir(&self.folder)
        })();
        result.map_err(|error| {
            let _ = fs::remove_dir_all(destination);
            Failure::storage(error)
        })
    }

    fn save_canvas(&self, state: &mut State) -> Result<(), Failure> {
        let visible = state.lower(state.layers.len());
        if let Some(old) = state.canvas.take() {
            state.recent_canvases.push(old);
            let remove = state.recent_canvases.len().saturating_sub(CANVAS_LIMIT);
            state.recent_canvases.drain(..remove);
        }
        if visible.is_empty() {
            state.canvas = None;
            return Ok(());
        }
        let png = self.render(state, visible.iter().map(String::as_str))?;
        let id = random_id()?;
        self.publish(&id, &[("canvas.png", &png)], None)?;
        state.canvas = Some(id);
        Ok(())
    }

    fn public(
        &self,
        state: &State,
        preview: Option<&Preview>,
        command_layer: Option<&str>,
    ) -> Result<Value, Failure> {
        let mut layers = Vec::new();
        for (index, layer) in state.layers.iter().enumerate() {
            let sample = state.sample(&layer.sample)?;
            layers.push(json!({
                "id": layer.id, "name":layer.name, "visible": layer.visible, "selection": sample.input.selection,
                "stale": sample.input.lower != state.lower(index), "step":sample.step,
                "seed":sample.seed, "provenance":sample.provenance,
                "patch":self.artifact_url(&sample.id, "patch.png"),
                "context": self.context_url(&sample.input.lower)
            }));
        }
        let mut result = json!({
            "version":state.version, "baseline":self.baseline, "canvas":self.canvas_url(state),
            "thumbnail":self.thumbnail_url(state), "layers":layers, "preview":null, "command_layer":command_layer
        });
        if let Some(preview) = preview {
            let sample = state.sample(&preview.sample)?;
            let context = self.context_url(&sample.input.lower);
            result["preview"] = json!({
                "id":preview.id, "layer_id":preview.layer_id, "selection":sample.input.selection,
                "step":sample.step, "denoiser_evaluations":preview.evaluations,
                "seed":sample.seed, "provenance":sample.provenance,
                "patch":(sample.step > 0).then(|| self.artifact_url(&sample.id, "patch.png")),
                "context":context,
                "canvas":if sample.step == 0 { context } else { self.artifact_url(&preview.id, "canvas.png") },
            });
        }
        Ok(result)
    }

    fn context_url(&self, lower: &[String]) -> String {
        if lower.is_empty() {
            self.baseline.clone()
        } else {
            self.artifact_url(&context_id(lower), "context.png")
        }
    }

    fn artifact(&self, state: &State, id: &str, name: &str) -> Result<Resp, Failure> {
        if !valid_id(id) {
            return Err(Failure::missing("no such detail artifact"));
        }
        let bytes = match name {
            "context.png" => {
                let lower = state
                    .samples
                    .iter()
                    .map(|sample| &sample.input.lower)
                    .find(|lower| !lower.is_empty() && context_id(lower) == id)
                    .ok_or_else(|| Failure::missing("no such detail source snapshot"))?;
                self.render(state, lower.iter().map(String::as_str))?
            }
            "canvas.png" if state.previews.iter().any(|preview| preview.id == id) => {
                let preview = state
                    .previews
                    .iter()
                    .find(|preview| preview.id == id)
                    .unwrap();
                self.render(state, preview.proposed.iter().map(String::as_str))?
            }
            "canvas.png"
                if state.canvas.as_deref() == Some(id)
                    || state.recent_canvases.iter().any(|canvas| canvas == id) =>
            {
                fs::read(self.path(id, name)).map_err(Failure::storage)?
            }
            "patch.png"
                if state
                    .samples
                    .iter()
                    .any(|sample| sample.id == id && sample.step > 0) =>
            {
                fs::read(self.path(id, name)).map_err(Failure::storage)?
            }
            _ => return Err(Failure::missing("no such detail artifact")),
        };
        Ok(immutable_png(Bytes::from(bytes)))
    }
}

fn immutable_png(bytes: Bytes) -> Resp {
    let mut response = content(bytes, "image/png");
    response.headers_mut().insert(
        "cache-control",
        HeaderValue::from_static("private, max-age=3600, immutable"),
    );
    response
}

fn context_id(lower: &[String]) -> String {
    sha256(lower.join("").as_bytes())[..32].to_owned()
}

pub(super) fn summary(root: &Path, tree: &str, revision: &str, prefix: &str) -> Option<Value> {
    let store = Store::new(root, tree, revision, prefix);
    let state = store.read().ok()?;
    (state.version > 0).then(|| json!({
        "version":state.version, "layer_count":state.layers.len(), "canvas":store.canvas_url(&state),
        "thumbnail":store.thumbnail_url(&state)
    }))
}

#[derive(Deserialize)]
struct WorkerResult {
    schema_version: u32,
    step: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    tile_b64: String,
    denoiser_evaluations: u32,
    #[serde(default)]
    seed: Value,
}

async fn sample_step(
    manager: &Arc<Manager>,
    peer: SocketAddr,
    store: &Store,
    state: &mut State,
    revision: &Revision,
    input: InputSnapshot,
    step: u32,
    allow_batches: bool,
) -> Result<(String, u32), Failure> {
    let mut previous = state
        .samples
        .iter()
        .filter(|sample| sample.input == input && sample.step <= step)
        .max_by_key(|sample| sample.step)
        .cloned();
    if let Some(cached) = previous.as_ref().filter(|sample| sample.step == step) {
        return Ok((cached.id.clone(), 0));
    }
    if step == 0 {
        let id = random_id()?;
        state.samples.push(Sample {
            id: id.clone(),
            input,
            step,
            seed: None,
            provenance: None,
        });
        return Ok((id, 0));
    }

    let from = previous.as_ref().map_or(0, |sample| sample.step);
    if step > i32::MAX as u32 || (!allow_batches && step - from > STEP_BUDGET) {
        return Err(Failure::invalid(format!("detail preview can advance at most {STEP_BUDGET} additional steps per request (cached step {from})")));
    }
    let (source_width, source_height) = detail_pixels::dimensions(&store.source()?)?;
    let alpha = input.selection.alpha((source_width, source_height))?;
    let layers = input
        .lower
        .iter()
        .map(|id| std::path::absolute(store.path(id, "checkpoint.bin")).map_err(Failure::storage))
        .collect::<Result<Vec<_>, _>>()?;
    let tree_dir = store
        .folder
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| Failure::storage("detail folder has no tree"))?;
    let checkpoint = read_checkpoint(tree_dir, revision).await?;
    let mut completed = from;
    let mut evaluations = 0;
    while completed < step {
        let target = step.min(completed + STEP_BUDGET);
        let stage = StagedCheckpoint::new(&store.folder)?;
        let rect = input.selection.rect();
        let mut detail = json!({
            "x":rect.x, "y":rect.y, "width":rect.width, "height":rect.height,
            "source_width":source_width, "source_height":source_height, "step":target,
            "layers":layers
        });
        if input.selection.mask_b64.is_some() {
            detail["mask_b64"] = json!(STANDARD.encode(&alpha));
        }
        if let Some(resume) = previous.as_ref().filter(|sample| sample.step > 0) {
            detail["resume_path"] = json!(std::path::absolute(
                store.path(&resume.id, "checkpoint.bin")
            )
            .map_err(Failure::storage)?);
        }
        let (parts, _) = Request::post(crate::protocol::ROUTE_IMAGE_EXPERIMENT)
            .header("content-type", "application/json")
            .body(())
            .unwrap()
            .into_parts();
        let message = json!({
            "action":"detail", "schema_version":crate::protocol::EXPERIMENT_SCHEMA,
            "settings":revision.settings.worker(), "opening_steps":revision.settings.opening_steps,
            "checkpoint_b64":checkpoint, "checkpoint_stage_path":stage.path(), "detail":detail
        });
        let body = Bytes::from(serde_json::to_vec(&message).map_err(Failure::storage)?);
        drop(message);
        let response = server::proxy(
            manager.clone(),
            &revision.settings.model,
            true,
            parts,
            crate::protocol::ROUTE_IMAGE_EXPERIMENT.into(),
            body,
            peer,
            Arc::new(Gone::default()),
        )
        .await;
        let status = response.status();
        let engine = response
            .extensions()
            .get::<provenance::WorkerExecutable>()
            .cloned();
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
                .unwrap_or("detail worker job failed");
            return Err(Failure(status, "experiment_worker_error", why.into()));
        }
        let output: WorkerResult = serde_json::from_slice(&body).map_err(Failure::worker)?;
        if output.schema_version != crate::protocol::EXPERIMENT_SCHEMA
            || output.step != target
            || output.denoiser_evaluations != target - completed
        {
            return Err(Failure::worker(
                "incompatible detail step returned by worker",
            ));
        }
        let tile = Rect {
            x: output.x,
            y: output.y,
            width: output.width,
            height: output.height,
        };
        let mut patch =
            detail_pixels::masked_patch(&decode_png(&output.tile_b64)?, tile, rect, &alpha)?;
        let provenance =
            tokio::task::spawn_blocking(move || GenerationProvenance::capture(engine.as_ref()))
                .await
                .ok()
                .flatten();
        if let Some(provenance) = &provenance {
            png_metadata::insert(&mut patch, provenance);
        }
        let id = random_id()?;
        if fs::metadata(stage.path()).map_err(Failure::storage)?.len() == 0 {
            return Err(Failure::worker(
                "worker returned an empty detail checkpoint",
            ));
        }
        store.publish(&id, &[("patch.png", &patch)], Some(&stage))?;
        let sample = Sample {
            id,
            input: input.clone(),
            step: target,
            seed: output.seed.as_u64(),
            provenance,
        };
        state.samples.push(sample.clone());
        previous = Some(sample);
        completed = target;
        evaluations += output.denoiser_evaluations;
    }
    Ok((previous.expect("advanced detail sample").id, evaluations))
}

#[derive(Deserialize)]
struct Versioned {
    expected_version: u64,
    idempotency_key: Option<String>,
}

#[derive(Deserialize)]
struct PreviewRequest {
    selection: Option<Selection>,
    step: u32,
    layer_id: Option<String>,
}

#[derive(Deserialize)]
struct ApplyRequest {
    preview_id: String,
}

#[derive(Deserialize)]
struct LayerRequest {
    layer_id: String,
}

#[derive(Deserialize)]
struct ToggleRequest {
    layer_id: String,
    visible: bool,
}

#[derive(Deserialize)]
struct RenameRequest {
    layer_id: String,
    name: String,
}

#[derive(Deserialize)]
struct ReorderRequest {
    layer_ids: Vec<String>,
}

fn fields<T: serde::de::DeserializeOwned>(body: &Value) -> Result<T, Failure> {
    serde_json::from_value(body.clone()).map_err(|err| Failure::invalid(err.to_string()))
}

async fn preview(
    manager: &Arc<Manager>,
    peer: SocketAddr,
    store: &Store,
    state: &mut State,
    revision: &Revision,
    request: PreviewRequest,
) -> Result<Value, Failure> {
    let edit_index = request
        .layer_id
        .as_deref()
        .map(|id| state.index(id))
        .transpose()?;
    let input = if let Some(index) = edit_index {
        let frozen = state.sample(&state.layers[index].sample)?;
        InputSnapshot {
            selection: request
                .selection
                .unwrap_or_else(|| frozen.input.selection.clone()),
            lower: frozen.input.lower.clone(),
        }
    } else {
        InputSnapshot {
            selection: request
                .selection
                .ok_or_else(|| Failure::invalid("a detail selection is required"))?,
            lower: state.lower(state.layers.len()),
        }
    };
    if let Some(preview) = state.previews.iter().rev().find(|preview| {
        preview.version == state.version
            && preview.layer_id == request.layer_id
            && state.samples.iter().any(|sample| {
                sample.id == preview.sample && sample.step == request.step && sample.input == input
            })
    }) {
        let mut cached = preview.clone();
        cached.evaluations = 0;
        return store.public(state, Some(&cached), None);
    }
    if request.step == 0 {
        input
            .selection
            .alpha(detail_pixels::dimensions(&store.source()?)?)?;
    }
    let (sample, evaluations) = sample_step(
        manager,
        peer,
        store,
        state,
        revision,
        input,
        request.step,
        false,
    )
    .await?;
    let mut proposed: Vec<_> = state
        .layers
        .iter()
        .enumerate()
        .filter(|(_, layer)| layer.visible)
        .map(|(index, layer)| {
            if Some(index) == edit_index {
                sample.clone()
            } else {
                layer.sample.clone()
            }
        })
        .collect();
    if edit_index.is_none() {
        proposed.push(sample.clone());
    }
    let preview = Preview {
        id: random_id()?,
        sample,
        version: state.version,
        layer_id: request.layer_id,
        evaluations,
        proposed,
    };
    dir(&store.folder).map_err(Failure::storage)?;
    state.previews.push(preview.clone());
    store.save(state)?;
    store.public(state, Some(&preview), None)
}

fn reorder(state: &mut State, layer_ids: &[String]) -> Result<(), Failure> {
    let unique: HashSet<_> = layer_ids.iter().collect();
    if layer_ids.len() != state.layers.len()
        || unique.len() != layer_ids.len()
        || state.layers.iter().any(|layer| !unique.contains(&layer.id))
    {
        return Err(Failure::invalid(
            "layer_ids must contain every layer exactly once",
        ));
    }
    let position: HashMap<_, _> = layer_ids
        .iter()
        .enumerate()
        .map(|(index, id)| (id, index))
        .collect();
    state.layers.sort_by_key(|layer| position[&layer.id]);
    Ok(())
}

async fn change(
    manager: &Arc<Manager>,
    peer: SocketAddr,
    store: &Store,
    state: &mut State,
    revision: &Revision,
    action: &str,
    body: &Value,
    receipt: Receipt,
) -> Result<Value, Failure> {
    let before = state.lower(state.layers.len());
    let layer_id = match action {
        "apply" => {
            let request: ApplyRequest = fields(body)?;
            let draft = state
                .previews
                .iter()
                .find(|preview| preview.id == request.preview_id)
                .ok_or_else(|| Failure::missing("no such detail preview"))?;
            if draft.version != state.version {
                return Err(Failure::conflict("detail stack changed after this preview"));
            }
            if state.sample(&draft.sample)?.step == 0 {
                return Err(Failure::invalid(
                    "choose at least one additional step before applying a layer",
                ));
            }
            let id = if let Some(id) = draft.layer_id.clone() {
                let index = state.index(&id)?;
                state.layers[index].sample = draft.sample.clone();
                id
            } else {
                let id = random_id()?;
                state.layers.push(Layer {
                    id: id.clone(),
                    visible: true,
                    name: format!("Detail {}", state.layers.len() + 1),
                    sample: draft.sample.clone(),
                });
                id
            };
            Some(id)
        }
        "toggle" => {
            let request: ToggleRequest = fields(body)?;
            let index = state.index(&request.layer_id)?;
            state.layers[index].visible = request.visible;
            Some(request.layer_id)
        }
        "rename" => {
            let request: RenameRequest = fields(body)?;
            let name = request.name.trim();
            if name.is_empty() || name.len() > 120 || name.chars().any(char::is_control) {
                return Err(Failure::invalid(
                    "detail layer name must contain 1–120 bytes without control characters",
                ));
            }
            let index = state.index(&request.layer_id)?;
            state.layers[index].name = name.to_owned();
            Some(request.layer_id)
        }
        "reorder" => {
            reorder(state, &fields::<ReorderRequest>(body)?.layer_ids)?;
            None
        }
        "delete" => {
            let request: LayerRequest = fields(body)?;
            let index = state.index(&request.layer_id)?;
            state.layers.remove(index);
            Some(request.layer_id)
        }
        "rebase" => {
            let request: LayerRequest = fields(body)?;
            let index = state.index(&request.layer_id)?;
            let previous = state.sample(&state.layers[index].sample)?;
            let input = InputSnapshot {
                selection: previous.input.selection.clone(),
                lower: state.lower(index),
            };
            let old_step = previous.step;
            let (sample, _) =
                sample_step(manager, peer, store, state, revision, input, old_step, true).await?;
            state.layers[index].sample = sample;
            Some(request.layer_id)
        }
        _ => unreachable!("validated detail action"),
    };
    if before != state.lower(state.layers.len()) {
        store.save_canvas(state)?;
    }
    state.version = state
        .version
        .checked_add(1)
        .ok_or_else(|| Failure::storage("detail version exhausted"))?;
    state.commands.push(Applied {
        receipt,
        layer_id: layer_id.clone(),
    });
    store.save(state)?;
    store.public(state, None, layer_id.as_deref())
}

fn command_receipt(key: String, body: &Value, action: &str) -> Result<Receipt, Failure> {
    if key.is_empty() || key.len() > 256 {
        return Err(Failure::invalid("idempotency_key must contain 1–256 bytes"));
    }
    let canonical =
        serde_json::to_vec(&json!([action, canonicalize(body)])).map_err(Failure::storage)?;
    Ok(Receipt {
        key,
        fingerprint: sha256(&canonical),
    })
}

async fn post(
    manager: Arc<Manager>,
    peer: SocketAddr,
    root: PathBuf,
    prefix: String,
    tree_id: String,
    revision_id: String,
    action: String,
    body: Value,
) -> Result<Resp, Failure> {
    let _guard = manager.experiments.for_tree(&tree_id).lock().await;
    let tree = read_tree(&root, &tree_id)?;
    let revision = finished(&tree, &revision_id)?;
    let store = Store::new(&root, &tree_id, &revision_id, &prefix);
    let mut state = store.read()?;
    let versioned: Versioned = fields(&body)?;
    let receipt = if matches!(action.as_str(), "preview" | "export") {
        None
    } else {
        let key = versioned
            .idempotency_key
            .ok_or_else(|| Failure::invalid("idempotency_key is required"))?;
        let receipt = command_receipt(key, &body, &action)?;
        if let Some(command) = state
            .commands
            .iter()
            .find(|command| command.receipt.key == receipt.key)
        {
            if command.receipt.fingerprint != receipt.fingerprint {
                return Err(Failure::conflict(
                    "idempotency key was already used with another detail command",
                ));
            }
            return Ok(server::json_resp(
                StatusCode::OK,
                &store.public(&state, None, command.layer_id.as_deref())?,
            ));
        }
        Some(receipt)
    };
    if versioned.expected_version != state.version {
        return Err(Failure::conflict(format!(
            "detail stack version changed to {}",
            state.version
        )));
    }
    if action == "export" {
        let canvas = state
            .canvas
            .as_ref()
            .map(|id| store.path(id, "canvas.png"))
            .unwrap_or_else(|| store.folder.with_file_name("preview.png"));
        let bytes = tokio::fs::read(canvas).await.map_err(Failure::storage)?;
        return Ok(content(Bytes::from(bytes), "image/png"));
    }
    let result = if let Some(receipt) = receipt {
        change(
            &manager, peer, &store, &mut state, revision, &action, &body, receipt,
        )
        .await?
    } else {
        preview(&manager, peer, &store, &mut state, revision, fields(&body)?).await?
    };
    Ok(server::json_resp(StatusCode::OK, &result))
}

fn finished<'a>(tree: &'a Tree, id: &str) -> Result<&'a Revision, Failure> {
    let revision = tree
        .revisions
        .iter()
        .find(|rev| rev.id == id)
        .ok_or_else(|| Failure::missing("no such revision"))?;
    if !eligible(revision) {
        return Err(Failure::conflict(
            "detail refinement requires a finished image",
        ));
    }
    Ok(revision)
}

async fn get(
    root: &Path,
    prefix: &str,
    tree: &str,
    revision: &str,
    tail: &[&str],
) -> Result<Resp, Failure> {
    finished(&read_tree(root, tree)?, revision)?;
    let store = Store::new(root, tree, revision, prefix);
    let state = store.read()?;
    match tail {
        [] => Ok(server::json_resp(
            StatusCode::OK,
            &store.public(&state, None, None)?,
        )),
        ["artifacts", id, "thumbnail.png"]
            if valid_id(id)
                && (state.canvas.as_deref() == Some(*id)
                    || state.recent_canvases.iter().any(|canvas| canvas == id)) =>
        {
            let bytes = thumbnails::get_image(store.folder.join(id), "canvas.png", None).await?;
            Ok(immutable_png(bytes))
        }
        ["artifacts", id, name] => {
            let (id, name) = (id.to_string(), name.to_string());
            tokio::task::spawn_blocking(move || store.artifact(&state, &id, &name))
                .await
                .map_err(Failure::storage)?
        }
        _ => Err(Failure::missing("no such detail route")),
    }
}

pub(super) async fn handle(
    manager: Arc<Manager>,
    request: Request<Incoming>,
    root: PathBuf,
    prefix: &str,
    peer: SocketAddr,
    tree: &str,
    revision: &str,
    tail: &[&str],
) -> Resp {
    if request.method() == Method::GET {
        return match get(&root, prefix, tree, revision, tail).await {
            Ok(response) => response,
            Err(err) => err.respond(Some(revision)),
        };
    }
    let (
        Method::POST,
        [action @ ("preview" | "export" | "apply" | "toggle" | "reorder" | "delete" | "rebase"
        | "rename")],
    ) = (request.method().clone(), tail)
    else {
        return Failure::missing("no such detail route").respond(Some(revision));
    };
    let (_, raw) = match server::read_body(&manager, request).await {
        Ok(raw) => raw,
        Err(response) => return response,
    };
    let body = match serde_json::from_slice(&raw) {
        Ok(body @ Value::Object(_)) => body,
        _ => return Failure::invalid("expected a detail JSON object").respond(Some(revision)),
    };
    match tokio::spawn(post(
        manager,
        peer,
        root,
        prefix.into(),
        tree.into(),
        revision.into(),
        (*action).into(),
        body,
    ))
    .await
    {
        Ok(Ok(response)) => response,
        Ok(Err(err)) => err.respond(Some(revision)),
        Err(err) => Failure::storage(err).respond(Some(revision)),
    }
}
