//! Durable workspaces reference independent experiment trees by ID.

use super::*;

const VERSION: u32 = 1;

#[derive(Deserialize, Serialize)]
struct Workspace {
    version: u32,
    id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    creation: Receipt,
    trees: Vec<Placement>,
    commands: Vec<Applied>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pending: Vec<Receipt>,
}

#[derive(Deserialize, Serialize)]
struct Placement {
    id: String,
    x: f64,
    y: f64,
}

#[derive(Deserialize, Serialize)]
struct Applied {
    receipt: Receipt,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tree: Option<String>,
}

impl Workspace {
    fn display_name(&self) -> String {
        self.name
            .clone()
            .unwrap_or_else(|| format!("Workspace {}", &self.id[..8]))
    }

    fn public(&self, command_tree: Option<&str>) -> Value {
        let mut result = json!({"id": self.id, "name": self.display_name(), "trees": self.trees});
        if let Some(id) = command_tree {
            result["command_tree"] = json!(id);
        }
        result
    }

    fn replay(&self, command: &Receipt) -> Result<Option<&Applied>, Failure> {
        let applied = self
            .commands
            .iter()
            .find(|applied| applied.receipt.key == command.key);
        let prior = applied.map(|applied| &applied.receipt).or_else(|| {
            self.pending
                .iter()
                .find(|pending| pending.key == command.key)
        });
        if prior.is_some_and(|prior| prior.fingerprint != command.fingerprint) {
            return Err(Failure::conflict(
                "idempotency key was already used with another workspace command",
            ));
        }
        Ok(applied)
    }

    fn default_placement(&self) -> (f64, f64) {
        let y = self.trees.iter().map(|tree| tree.y).reduce(f64::max);
        (0.0, y.map_or(0.0, |y| y + 400.0))
    }
}

fn folder(root: &Path, id: &str) -> PathBuf {
    root.join("workspaces").join(id)
}

fn read(root: &Path, id: &str) -> Result<Workspace, Failure> {
    if !valid_id(id) {
        return Err(Failure::missing("no such experiment workspace"));
    }
    let bytes = fs::read(folder(root, id).join("workspace.json")).map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            Failure::missing("no such experiment workspace")
        } else {
            Failure::storage(err)
        }
    })?;
    let workspace: Workspace = serde_json::from_slice(&bytes).map_err(Failure::storage)?;
    if workspace.version != VERSION
        || workspace.id != id
        || workspace.trees.iter().any(|tree| !valid_id(&tree.id))
    {
        return Err(Failure::storage(
            "invalid or incompatible workspace manifest",
        ));
    }
    Ok(workspace)
}

pub(super) fn get(root: &Path, id: &str) -> Result<Value, Failure> {
    Ok(read(root, id)?.public(None))
}

pub(super) fn list(root: &Path) -> Result<Value, Failure> {
    let directory = match fs::read_dir(root.join("workspaces")) {
        Ok(directory) => directory,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(json!({"workspaces": []})),
        Err(err) => return Err(Failure::storage(err)),
    };
    let mut entries = Vec::new();
    for entry in directory {
        let entry = entry.map_err(Failure::storage)?;
        let id = entry.file_name();
        let Some(id) = id.to_str().filter(|id| valid_id(id)) else {
            continue;
        };
        let ws = match read(root, id) {
            Ok(ws) => ws,
            // The directory can appear just before the first atomic manifest rename.
            Err(err) if err.0 == StatusCode::NOT_FOUND => continue,
            Err(err) => return Err(err),
        };
        entries.push((ws.display_name(), ws.id, ws.trees.len()));
    }
    entries.sort_by_cached_key(|(name, id, _)| (name.to_lowercase(), id.clone()));
    let entries: Vec<_> = entries
        .into_iter()
        .map(|(name, id, count)| json!({"id":id, "name":name, "tree_count":count}))
        .collect();
    Ok(json!({"workspaces": entries}))
}

fn workspace_name(value: Value) -> Result<String, Failure> {
    value
        .as_str()
        .map(str::trim)
        .filter(|name| {
            !name.is_empty() && name.chars().count() <= 80 && !name.chars().any(char::is_control)
        })
        .map(str::to_owned)
        .ok_or_else(|| Failure::invalid("workspace name must be 1 to 80 characters on one line"))
}

fn save(root: &Path, workspace: &Workspace) -> Result<(), Failure> {
    let path = folder(root, &workspace.id);
    dir(&path).map_err(Failure::storage)?;
    let data = serde_json::to_vec(workspace).map_err(Failure::storage)?;
    write_manifest(&path, "workspace.json", &data)
}

pub(super) enum Action {
    Create,
    Rename { workspace: String },
    Attach { workspace: String },
    Place { workspace: String, tree: String },
}

impl Action {
    pub(super) async fn run(
        self,
        manager: Arc<Manager>,
        peer: SocketAddr,
        root: PathBuf,
        mut body: Value,
    ) -> Result<Value, Failure> {
        let key = body["idempotency_key"]
            .as_str()
            .ok_or_else(|| Failure::invalid("idempotency_key is required"))?
            .to_owned();
        let name = match &self {
            Self::Create => "workspace-create",
            Self::Rename { .. } => "workspace-rename",
            Self::Attach { .. } => "workspace-attach",
            Self::Place { .. } => "workspace-place",
        };
        let command = receipt(
            &Input {
                idempotency_key: Some(key),
                ..Input::default()
            },
            &body,
            name,
        )?
        .expect("workspace key is present");
        let fields = body.as_object_mut().expect("validated request object");
        fields.remove("idempotency_key");
        let (id, placement_tree) = match self {
            Self::Create => {
                let name = fields.remove("name").map(workspace_name).transpose()?;
                if !fields.is_empty() {
                    return Err(Failure::invalid("unexpected fields for workspace creation"));
                }
                return create_workspace(&manager, &root, command, name).await;
            }
            Self::Rename { workspace: id } => {
                let name = workspace_name(fields.remove("name").unwrap_or(Value::Null))?;
                if !fields.is_empty() {
                    return Err(Failure::invalid("unexpected fields for workspace rename"));
                }
                let _guard = manager.experiments.for_workspace(&id).lock().await;
                let mut workspace = read(&root, &id)?;
                if workspace.replay(&command)?.is_none() {
                    workspace.name = Some(name);
                    workspace.commands.push(Applied {
                        receipt: command,
                        tree: None,
                    });
                    save(&root, &workspace)?;
                }
                return Ok(workspace.public(None));
            }
            Self::Attach { workspace } => (workspace, None),
            Self::Place { workspace, tree } => (workspace, Some(tree)),
        };
        // Placement is keyed by a path parameter, so include it in the fingerprint.
        let command = match &placement_tree {
            Some(tree) => Receipt {
                fingerprint: sha256(format!("{}:{tree}", command.fingerprint).as_bytes()),
                ..command
            },
            None => command,
        };

        let placement = match (fields.remove("x"), fields.remove("y")) {
            (None, None) if placement_tree.is_none() => None,
            (Some(x), Some(y)) => Some((coordinate(x)?, coordinate(y)?)),
            _ => {
                return Err(Failure::invalid(
                    "provide both x and y placement coordinates",
                ))
            }
        };
        let lock = manager.experiments.for_workspace(&id);
        let mut guard = lock.lock().await;
        let mut workspace = read(&root, &id)?;
        if let Some(tree) = workspace.replay(&command)? {
            return Ok(workspace.public(tree.tree.as_deref()));
        }
        let tree = match placement_tree {
            Some(tree) => {
                if !fields.is_empty() {
                    return Err(Failure::invalid("unexpected fields for placement"));
                }
                let existing = workspace
                    .trees
                    .iter_mut()
                    .find(|entry| entry.id == tree)
                    .ok_or_else(|| Failure::missing("tree is not attached to this workspace"))?;
                (existing.x, existing.y) = placement.expect("placement coordinates required");
                tree
            }
            None => {
                let tree = match fields.remove("tree_id") {
                    Some(tree) => {
                        if !fields.is_empty() {
                            return Err(Failure::invalid("unexpected fields for tree attachment"));
                        }
                        let id = tree
                            .as_str()
                            .ok_or_else(|| Failure::invalid("tree_id must be a string"))?;
                        read_tree(&root, id)?.id
                    }
                    None => {
                        let input = serde_json::from_value::<Input>(body)
                            .map_err(|err| Failure::invalid(err.to_string()))?;
                        let tree_command = Receipt {
                            key: command.key.clone(),
                            fingerprint: command.fingerprint.clone(),
                        };
                        // Reserve the command key without holding the workspace during inference.
                        if !workspace
                            .pending
                            .iter()
                            .any(|pending| pending.key == command.key)
                        {
                            workspace.pending.push(tree_command.clone());
                            save(&root, &workspace)?;
                        }
                        drop(guard);
                        let namespace = format!("workspace-tree:{id}");
                        let tree = create(
                            manager.clone(),
                            peer,
                            root.clone(),
                            input,
                            Some(tree_command),
                            Some(&namespace),
                        )
                        .await?
                        .id;
                        guard = lock.lock().await;
                        workspace = read(&root, &id)?;
                        if let Some(prior) = workspace.replay(&command)? {
                            return Ok(workspace.public(prior.tree.as_deref()));
                        }
                        workspace
                            .pending
                            .retain(|pending| pending.key != command.key);
                        tree
                    }
                };
                if !workspace.trees.iter().any(|entry| entry.id == tree) {
                    let (x, y) = placement.unwrap_or_else(|| workspace.default_placement());
                    workspace.trees.push(Placement {
                        id: tree.clone(),
                        x,
                        y,
                    });
                }
                tree
            }
        };
        workspace.commands.push(Applied {
            receipt: command,
            tree: Some(tree.clone()),
        });
        save(&root, &workspace)?;
        drop(guard);
        Ok(workspace.public(Some(&tree)))
    }
}

fn coordinate(value: Value) -> Result<f64, Failure> {
    value
        .as_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| Failure::invalid("placement coordinates must be finite numbers"))
}

async fn create_workspace(
    manager: &Manager,
    root: &Path,
    command: Receipt,
    name: Option<String>,
) -> Result<Value, Failure> {
    let secret = store_secret(manager, root).await?;
    let id = creation_id(&secret, Some("workspace"), &command.key);
    let _guard = manager.experiments.for_workspace(&id).lock().await;
    match read(root, &id) {
        Ok(workspace) if workspace.creation.fingerprint == command.fingerprint => {
            return Ok(workspace.public(None));
        }
        Ok(_) => return Err(Failure::conflict("workspace creation ID collision")),
        Err(err) if err.0 == StatusCode::NOT_FOUND => {}
        Err(err) => return Err(err),
    }
    let workspace = Workspace {
        version: VERSION,
        id,
        name,
        creation: command,
        trees: Vec::new(),
        commands: Vec::new(),
        pending: Vec::new(),
    };
    save(root, &workspace)?;
    Ok(workspace.public(None))
}
