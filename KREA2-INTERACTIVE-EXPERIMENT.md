# Interactive Krea2 denoising experiment

## Using the Phase 1 lab

For rollout commands and a first comparison, follow the [lab README](manager/assets/experiments/README.md).

Open `/v1/experiments` on the Radiance manager. Enter your manager API key when prompted.
The seed screen starts with a ceramic teapot and seed 42. Choose a stack, check the displayed
adapter weights, and create the tree. **Continue** advances one denoising step. To compare
materials, finish a baseline, restart with the same seed, and change ceramic to glass at the
step you want to study. Choose a saved baseline step in **Compare with**. The revision
history keeps both runs, and the tree URL reopens the experiment.

**Noise inspector** lets you drag a rectangle or enter its coordinates. Preview the field
and mask, then choose **Apply and continue**. The intervention applies once. For a
different LoRA stack, select **New tree from these settings**.

### Running the deterministic check

On a manager running this build, the following command generates real images and retains
its test trees in the configured `experiment-store`. It requires Pillow for decoded pixel
comparisons. The JSON receipt includes tree IDs, continuation digests and measured boundary
timings. It checks an uninterrupted reference against bounded advances, compares final
pixels with the ordinary generation route, and exercises prompt, restart and noise replay.

```sh
python3 scripts/check-image-experiment.py --key-file runtime/manager/api-keys
```

## Experiment

Start with “a red ceramic teapot on a white table.” Inspect the initial noise and advance one denoising step at a time. Compare an unchanged baseline against runs where “ceramic” becomes “glass” early, midway, or late in the trajectory. Repeat one intervention with noise over the teapot body. Start another run with “glass” from step zero to see the effect of using the new prompt throughout. Phase 1 supports sequential comparisons. Phase 2 adds forks from saved checkpoints after Phase 1 passes validation.

## Phase 1 — Seed screen and tree identity

At step zero, select the Krea2 generation model and its LoRA configuration. Populate choices from the existing generation route and LoRA catalog, including the configured default, the base profile with no LoRA, named stacks, and supported custom adapter selections. Show the resolved adapters and weights. The prompt, model selection, and seed remain editable while inspecting the initial noise.

Atomically lock the model name and the ordered adapter names and weights when the server accepts the first diffusion advance. A concurrent edit from a second tab must obey the same lock. Present this selection read-only on every subsequent branch and restart, including when revisiting step zero. Preserve the selection if someone edits the catalog profile. Resolve the saved names on the serving worker and identify any adapter it cannot load. Record the serving build checksums and generation time when available. Resume a saved latent across rebuilds and updates to files or engine settings.

**New tree from these settings** copies the setup into an editable seed screen. Use this action to compare different stacks.

## Phase 1 — Inspect and intervene

Show the initial noise as a labeled visualization. After each denoising step, pause and show the previous and current previews side by side, the completed step count, and the prompt and seed used. Intermediate previews show the model’s clean-image estimate. The last step returns the final decoded image.

| Action | Result |
| --- | --- |
| Continue | Execute exactly one step with the current settings and publish its result. |
| Apply and continue | Restore the current checkpoint, re-encode an edited prompt, apply any requested noise once, and run the next step. Retain the before image for comparison. |
| Apply and restart | Start a new trajectory at step zero in the same tree with the edited prompt and seed. Show the new initial noise before the first step. Retain the previous trajectory and link the restart to its source revision. |

A mid-run seed edit controls future random draws. With a deterministic sampler and noise injection disabled, the next image can stay identical. Explain this next to the seed control. A restart uses the seed to regenerate the initial latent.

Provide a noise inspector with seeded Gaussian noise, strength, grain size, and whole-image or feathered rectangular placement on the preview. Show the proposed noise field and mask before applying them. Express strength relative to the upcoming step’s noise scale. Generate coarse grain on a smaller grid, interpolate and normalize it before masking, and map the selected area into latent coordinates. Record the resolved noise seed, algorithm version, strength, grain, and mask.

## Reusable server hooks and trace

- Extend the existing image driver at initialization, completed denoising step, and final decode. Use the existing preview scheduling boundary before the next step overwrites the preview latent. Provide opt-in hooks to observe a boundary, export and restore state, replace conditioning, and transform the latent before the next step. Advertise capabilities per model and sampler. Qualify Krea2 text-to-image first.
- Run each advance as a bounded engine job. Save the continuation latent, sampler history, schedule position, RNG state, conditioning or reproducible inputs, and resolved configuration and asset identities. Save the preview separately. Release the lane once the checkpoint is durable so ordinary requests can run while the browser waits.
- Serve the UI and authenticated creation, inspection, advance, restart, and artifact routes under the manager’s experiment interface at `/v1/experiments`. The manager owns session metadata and routing. The normal worker performs inference and serializes checkpoints. Update and version both sides of the worker contract. Preserve the ordinary image API’s existing preview behavior.
- Record step zero and each completed action as immutable revisions. Store parent, action, resolved settings, preview, and checkpoint digest. Commands carry an expected revision and an idempotency key. Publish a revision only after its artifacts are complete. Report storage and compatibility failures against the selected revision and keep the last successful result accessible.

## Phase 2 — Branch canvas

Use each step’s output thumbnail as its node. Lay steps left to right and forks on separate rows. Start each row expanded. Put a collapse control on the first card of each tree or fork. Fold the row into a stack there with its last step on top. Clicking the stack expands the row. Provide workspace-wide collapse and expand controls independently of zoom. Keep the connections between rows visible. Support pan, zoom, fit-to-tree, and click-to-focus. Focusing shows the full preview, settings, incoming edit, and controls to fork or compare. A fork restores the selected checkpoint and retains all descendants.

Give each node an opaque storage ID and a readable address. For example, `R/7a/12b@15` means take child a at step 7, then child b at step 12, and inspect step 15. Assign stable sibling labels in creation order (a through z, then aa onward). A base-50 step digit alone cannot distinguish two forks created at the same step. Explicit step and sibling fields distinguish them and remain legible when a schedule exceeds 50 steps.

## Validation gate

1. Through the manager, compare uninterrupted Krea2 generation with pause-and-continue at every boundary. Check continuation tensor hashes and final decoded pixels on the same deterministic build and backend. Investigate any divergence before enabling branching.
2. Confirm that prompt edits first affect the following step, a restart matches a fresh run with the edited settings, repeating a noise intervention reproduces it, and the injected latent delta is zero outside the mask before denoising.
3. Change stacks before the first advance, race a stack edit against that advance, and attempt model changes through continue, restart, and historical step-zero actions. After editing a named stack in the catalog, verify that the existing tree uses its saved adapter names and weights and a new tree can choose the edited stack. Replace an adapter file or engine build and continue from the saved checkpoint in the same tree.
4. Resume after a browser disconnect and a worker restart. Exercise stale and duplicate commands, interrupted checkpoint writes, and ordinary image requests while paused. Measure checkpoint size, save and restore times, preview latency, and lane occupancy.
5. After Phase 1 passes, validate two forks from one step, a nested fork, reopening an older node after server restart, and navigation of a tree larger than the viewport. Confirm each thumbnail, address, and incoming edit resolves to its original checkpoint.
