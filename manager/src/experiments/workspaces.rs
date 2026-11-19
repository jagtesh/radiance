//! Durable workspaces reference independent experiment trees by ID.

use super::*;

const VERSION: u32 = 1;

#[derive(Deserialize, Serialize)]
struct Workspace {
    version: u32,
    id: String,
    creation: Receipt,
    trees: Vec<Placement>,
    commands: Vec<Applied>,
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
    tree: String,
}

impl Workspace {
    fn public(&self, command_tree: Option<&str>) -> Value {
        let mut result = json!({"id": self.id, "trees": self.trees});
        if let Some(id) = command_tree {
            result["command_tree"] = json!(id);
        }
        result
    }

    fn replay(&self, command: &Receipt) -> Result<Option<&str>, Failure> {
        match self
            .commands
            .iter()
            .find(|applied| applied.receipt.key == command.key)
        {
            Some(applied) if applied.receipt.fingerprint == command.fingerprint => {
                Ok(Some(&applied.tree))
            }
            Some(_) => Err(Failure::conflict(
                "idempotency key was already used with another workspace command",
            )),
            None => Ok(None),
        }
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

fn save(root: &Path, workspace: &Workspace) -> Result<(), Failure> {
    let path = folder(root, &workspace.id);
    dir(&path).map_err(Failure::storage)?;
    let data = serde_json::to_vec(workspace).map_err(Failure::storage)?;
    write_manifest(&path, "workspace.json", &data)
}

pub(super) enum Action {
    Create,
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
                if !fields.is_empty() {
                    return Err(Failure::invalid("unexpected fields for workspace creation"));
                }
                return create_workspace(&manager, &root, command).await;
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

        let _guard = manager.experiments.for_workspace(&id).lock().await;
        let mut workspace = read(&root, &id)?;
        if let Some(tree) = workspace.replay(&command)? {
            return Ok(workspace.public(Some(tree)));
        }

        let placement = match (fields.remove("x"), fields.remove("y")) {
            (None, None) if placement_tree.is_none() => workspace.default_placement(),
            (Some(x), Some(y)) => (coordinate(x)?, coordinate(y)?),
            _ => {
                return Err(Failure::invalid(
                    "provide both x and y placement coordinates",
                ))
            }
        };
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
                (existing.x, existing.y) = placement;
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
                        // Stable across retries even if the tree manifest was committed before
                        // the workspace manifest. Workspace commands have a separate key space.
                        let tree_command = Receipt {
                            key: command.key.clone(),
                            fingerprint: command.fingerprint.clone(),
                        };
                        let namespace = format!("workspace-tree:{id}");
                        create(
                            manager.clone(),
                            peer,
                            root.clone(),
                            input,
                            Some(tree_command),
                            Some(&namespace),
                        )
                        .await?
                        .id
                    }
                };
                if !workspace.trees.iter().any(|entry| entry.id == tree) {
                    workspace.trees.push(Placement {
                        id: tree.clone(),
                        x: placement.0,
                        y: placement.1,
                    });
                }
                tree
            }
        };
        workspace.commands.push(Applied {
            receipt: command,
            tree: tree.clone(),
        });
        save(&root, &workspace)?;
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
        creation: command,
        trees: Vec::new(),
        commands: Vec::new(),
    };
    save(root, &workspace)?;
    Ok(workspace.public(None))
}
