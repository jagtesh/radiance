use super::*;

// The replacement tree is invisible until the replay and requested advance both succeed.
struct DraftDirectory(PathBuf);

impl Drop for DraftDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn trajectory<'a>(
    manager: &Manager,
    tree: &'a Tree,
    selected: &'a Revision,
) -> Result<Vec<&'a Revision>, Failure> {
    let mut history: Vec<&Revision> = Vec::new();
    let mut current = selected;
    loop {
        if current.total_steps != selected.total_steps
            || !current.settings.matches_recipe(manager, &selected.settings)
            || current
                .tensor_digest
                .as_deref()
                .is_none_or(|d| !valid_tensor_digest(d))
        {
            return Err(Failure::conflict(
                "the saved trajectory is missing compatible tensor digests or pins",
            ));
        }
        history.push(current);
        if current.step == 0 {
            break;
        }
        current = current
            .parent
            .as_ref()
            .and_then(|id| tree.revisions.iter().find(|revision| &revision.id == id))
            .filter(|parent| parent.step.checked_add(1) == Some(current.step))
            .ok_or_else(|| Failure::conflict("the saved trajectory has a missing step"))?;
    }
    history.reverse();
    Ok(history)
}

pub(super) async fn run(
    manager: Arc<Manager>,
    peer: SocketAddr,
    root: &Path,
    id: String,
    mut input: Input,
    receipt: Receipt,
    old: Tree,
    source: Source,
) -> Result<Tree, Failure> {
    let selected = old
        .revisions
        .iter()
        .find(|revision| revision.id == source.revision)
        .ok_or_else(|| Failure::missing("no such source revision"))?;
    let history = trajectory(&manager, &old, selected)?;
    let noise = input.noise.take();
    let (mut requested, _) = input.settings(Some(&selected.settings), true)?;
    if selected.step == 0 && requested.seed != selected.settings.seed {
        return Err(Failure::conflict(
            "regenerate the step-zero preview before advancing with a different seed",
        ));
    }
    let next_step = selected
        .step
        .checked_add(1)
        .ok_or_else(|| Failure::conflict("step count overflow"))?;
    requested.assets = assets::resolve_rebuild(
        &manager,
        &requested.model,
        requested.adapters(),
        &selected.settings.assets,
    )
    .map_err(Failure::conflict)?;
    let pins = requested.assets.clone();

    let staging = root.join(format!(".rebuild-{}", random_id()?));
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&staging)
        .map_err(Failure::storage)?;
    let draft = DraftDirectory(staging);
    let tree_dir = draft.0.join(&id);
    let mut tree = Tree {
        version: MANIFEST_VERSION,
        id,
        locked: false,
        pinned_revision: None,
        source: Some(source),
        revisions: Vec::new(),
    };
    for revision in history {
        let (parent, checkpoint) = if revision.step == 0 {
            (None, None)
        } else {
            let parent = tree.head();
            (
                Some(parent.id.clone()),
                Some(read_checkpoint(&tree_dir, parent).await?),
            )
        };
        let (settings, boundary, stage) =
            replay_boundary(manager.clone(), peer, root, revision, &pins, checkpoint).await?;
        tree = publish(
            manager.binary.clone(),
            draft.0.clone(),
            tree,
            parent,
            if revision.step == 0 {
                "create"
            } else {
                "advance"
            }
            .into(),
            settings,
            None,
            boundary,
            stage,
        )
        .await?;
    }
    let parent = tree.head().id.clone();
    let checkpoint = read_checkpoint(&tree_dir, tree.head()).await?;
    let stage = StagedCheckpoint::new(root)?;
    let boundary = worker_job(
        manager.clone(),
        peer,
        &requested,
        "advance",
        Some(checkpoint),
        noise,
        Some(&stage),
    )
    .await?;
    assets::verify(&manager, &pins).map_err(Failure::conflict)?;
    if boundary.step != next_step || boundary.steps != selected.total_steps {
        return Err(Failure::worker(
            "worker returned an unexpected step or schedule length",
        ));
    }
    tree.locked = true;
    tree.pinned_revision = Some(tree.revisions[0].id.clone());
    let tree = publish(
        manager.binary.clone(),
        draft.0.clone(),
        tree,
        Some(parent),
        "advance".into(),
        requested,
        Some(receipt),
        boundary,
        stage,
    )
    .await?;
    fs::rename(&tree_dir, root.join(&tree.id)).map_err(Failure::storage)?;
    sync_dir(root).map_err(Failure::storage)?;
    Ok(tree)
}

async fn replay_boundary(
    manager: Arc<Manager>,
    peer: SocketAddr,
    root: &Path,
    revision: &Revision,
    pins: &Value,
    checkpoint: Option<String>,
) -> Result<(Settings, Boundary, StagedCheckpoint), Failure> {
    let mut settings = revision.settings.clone();
    settings.assets = pins.clone();
    let stage = StagedCheckpoint::new(root)?;
    let boundary = worker_job(
        manager.clone(),
        peer,
        &settings,
        if checkpoint.is_some() {
            "advance"
        } else {
            "initial"
        },
        checkpoint,
        revision.noise.clone(),
        Some(&stage),
    )
    .await?;
    assets::verify(&manager, pins).map_err(Failure::conflict)?;
    if boundary.step != revision.step
        || boundary.steps != revision.total_steps
        || boundary.tensor_digest != revision.tensor_digest
    {
        return Err(Failure::conflict(format!(
            "rebuild stopped at step {} because the current engine did not reproduce the saved tensor",
            revision.step,
        )));
    }
    Ok((settings, boundary, stage))
}

pub(super) async fn checkpoint(
    manager: Arc<Manager>,
    peer: SocketAddr,
    root: &Path,
    tree: &Tree,
    selected: &Revision,
    settings: &mut Settings,
) -> Result<(String, bool), Failure> {
    if assets::verify(&manager, &settings.assets).is_ok() {
        return Ok((
            read_checkpoint(&root.join(&tree.id), selected).await?,
            false,
        ));
    }
    let pins = assets::resolve_rebuild(
        &manager,
        &settings.model,
        settings.adapters(),
        &settings.assets,
    )
    .map_err(Failure::conflict)?;
    let mut checkpoint = None;
    for revision in trajectory(&manager, tree, selected)? {
        let (recipe, boundary, stage) =
            replay_boundary(manager.clone(), peer, root, revision, &pins, checkpoint).await?;
        validate_boundary(&boundary, &recipe)?;
        checkpoint = Some(
            tokio::task::spawn_blocking(move || stage.encode())
                .await
                .map_err(Failure::storage)??,
        );
    }
    let checkpoint = checkpoint.ok_or_else(|| Failure::conflict("missing replay checkpoint"))?;
    settings.assets = pins;
    Ok((checkpoint, true))
}
