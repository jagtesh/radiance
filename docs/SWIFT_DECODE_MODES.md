# Swift decode modes

Default selected by the user on 2026-11-09: **neural DF16**, with the CPU-first
n-gram cascade off. This is a deployment setting for Swift, explicitly passing
`--num-speculative-tokens 15`. Sixteen rows means one anchor plus fifteen proposals.
The checkpoint was trained at eight rows; DF16 is the tested alternative operating
point, not a different set of model weights.

The matched runtime is `build/releases/dflash-df16-abi37-20261109`. Always change the
engine and `RADIANCE_HOME` together. Old bundles lack the wider-history GDN fix;
adding a depth flag to an old executable is insufficient.

All downloaded DFlash models now have the same DF16 deployment selection:
Swift, Qwen AMD and Glimmer. See [DFlash defaults](DFLASH_DEFAULTS.md) for the
inventory, shared migration command and validation boundaries. The Swift-only
helper below remains available for choosing a different mode for Swift alone.

## Persistent switch

From `/opt/radiance`, select a saved mode with:

```sh
python3 scripts/swift-decode-mode.py df16
```

Replace `df16` with a name below. The helper updates the standalone configuration,
three Swift router profile templates and existing generated Swift router profiles.
It records before/after snapshots under `results/swift-decode-default/`. It preserves
context, headroom, concurrency, sampling and image-budget policy. It does not start,
stop or restart a process. Router profiles are read when a backend starts; the
saved choice applies on its next ordinary load. A resident backend keeps its mode
and KV until then. `--check` prints the planned flags and paths without writing.

| Mode | Neural proposals | CPU proposal ceiling | CPU-first routing | Target capacity |
|---|---:|---:|---|---:|
| `df16` **default** | 15 | off | off | 16 rows |
| `df8` trained control | 7 | off | off | 8 rows |
| `ngram8` | 7 | 7 | on | 8 rows |
| `ngram16` | 7 | 15 | on | 16 rows |
| `ngram16-df16` | 15 | 15 | on | 16 rows |

The `ngram8` deployment preset uses compact eight-row history. The recent shared
cache screening case named `ngram8` instead used sixteen-row allocated history
with a request limit of seven drafts; its exact configuration and numbers remain
in the benchmark receipts. A capacity change can change dispatch, timing and text.

The standalone `./start.sh` / `scripts/serve-swift-abliterated.sh` reads
`DRAFT_MODE` and `RADIANCE_BUILD` from `deploy/swift-abliterated.conf`.
A one-off standalone override is:

```sh
RADIANCE_DRAFT_MODE=ngram16 ./start.sh
```

Trailing native CLI flags override the launcher defaults. Equivalent native flags:

| Mode | Flags after `--model MODEL` |
|---|---|
| DF16 | `--num-speculative-tokens 15 --draft-ngram-first off --draft-ngram-max 0` |
| DF8 | `--num-speculative-tokens 7 --draft-ngram-first off --draft-ngram-max 0` |
| N-gram8 + DF8 | `--num-speculative-tokens 7 --draft-ngram-first on --draft-ngram-max 7` |
| N-gram16 + DF8 | `--num-speculative-tokens 7 --draft-ngram-first on --draft-ngram-max 15` |
| N-gram16 + DF16 | `--num-speculative-tokens 15 --draft-ngram-first on --draft-ngram-max 15` |

Use `--draft-window fixed`, the default, for these reproducible presets. Unadorned
native `--num-speculative-tokens auto` still follows checkpoint metadata; the
Swift deployment explicitly selects DF16. Other model deployments retain their
own configuration.

## Request-level switching inside an enabled cascade

On `/completion`, `/v1/completions` or `/v1/chat/completions`, supply:

```json
{"draft_ngram_tokens": 0}
```

- `-1` inherits deployment, `0` selects neural-only within the resident serialized
  cascade, and `3..capacity` caps CPU proposals. Eight/sixteen rows use limits 7/15.
- This preserves the resident target prefix cache. It cannot enable a CPU cascade
  on the DF16 default server or change DFlash2's neural query shape.
- To reproduce the shared sixteen-row-history screen, start `ngram16`, then use
  limits 0, 7 and 15. Its neural-only request control includes cascade/history
  overhead and is not identical to the normal DF8 pipeline.

## Verify the selected runtime

`/server_info` should report `engine.speculation.depth: 15` and
`engine.draft_ngram_first: false` for default DF16. Its process must use the
matched release's executable and architecture/kernel plugins. Use a private port
for isolated checks; do not start a second owner on the router's public port.

Results and quality boundaries are recorded in
[the full benchmark report](../results/ngram-first/decode-profiles/README.md).
The 84-request screen and 16 long confirmations do not establish a universal winner:
DF16 helped reasoning and copying; CPU16 helped long copying more. Code/reasoning
outputs changed materially and every reviewed answer retained correctness defects.
Copy continuations matched across modes but exhausted the 32K context. This
DF16 default is the user's deployment choice. Thirty-two-row Qwen35 profiles are
blocked because the current GDN replay layout cannot safely support them.

## Freeze a future build

Build the engine and plugins together, then freeze and select the complete bundle:

```sh
python3 scripts/package-native-swift.py --build build/rebased-gpu --release build/releases/NEW_RELEASE --draft-mode df16
python3 scripts/swift-decode-mode.py df16 --runtime build/releases/NEW_RELEASE
```

Packaging fails if the destination already exists. Validate a new bundle on a
private port before selecting it. The current bundle passed a cached 128-token
DF16 GPU smoke: reported depth 15, CPU-first false, and normal child exit. This
was an isolated single-request check, not renewed concurrency/co-residency qualification.
The public router was offline when the saved default was changed; it was not started.
