# radiance manager: deploy and operate

`build/bin/radiance-manager` is the public inference endpoint on **:8000** and the parent of every
radiance engine on this machine. Design: [docs/MANAGER.md](../../docs/MANAGER.md). It replaced
llama-swap, which stays installed and disabled as the rollback
([deploy/llama-swap/README.md](../llama-swap/README.md)).

```text
systemd -> radiance-manager.service -> build/bin/radiance-manager   :8000, keys, routing, holds, logs
                                         |-- build/bin/radiance --served-model-name radiance-swift --port 18608 ...
                                         `-- ... one child per model, started on its first request
```

## Files

| What | Where |
| --- | --- |
| Every option: engines (`[global]`, `[text]`, `[image]`, `[model:NAME]`) and the manager (`[manager]`, `[manager:NAME]`) | `radiance.conf` (checked in); defaults and comments in `radiance.defaults.conf` |
| Parameter-set IDs (krea2-skye, radiance-swift-ftp, -ftp-nothink) | `deploy/manager/presets.json` |
| API keys (one a line, 0600) | `runtime/manager/api-keys` (not in git; copied from llama-swap's `apiKeys`) |
| The manager-worker contract | `core/manager_protocol.h`, mirrored in `manager/src/protocol.rs` |
| Unit, cut-over, rollback | `deploy/manager/radiance-manager.service`, `cutover.sh`, `rollback-to-llama-swap.sh` |
| Source and tests | `manager/` (Rust, built by `ninja -C build` into `build/bin/radiance-manager`) |

## Everyday operations

```sh
curl -s localhost:8000/health                                   # OK (no key)
curl -s -H "Authorization: Bearer $KEY" localhost:8000/manager/status | python3 -m json.tool
curl -s -H "Authorization: Bearer $KEY" localhost:8000/running   # llama-swap's shape
journalctl -u radiance-manager -f                                # every engine's output as [model] line
curl -sN -H "Authorization: Bearer $KEY" localhost:8000/logs/stream/upstream   # the same, live
curl -s -H "Authorization: Bearer $KEY" 'localhost:8000/logs?model=radiance-swift&lines=200'
build/bin/radiance-manager --check                               # config, handshake, every worker resolves
build/bin/radiance-manager --print-config                        # the manager's options and sources
```

Control (loopback only, no key needed from this host):

| Action | Command | Effect |
| --- | --- | --- |
| Apply a radiance.conf edit | `systemctl reload radiance-manager` or `curl -X POST localhost:8000/manager/reload` | routing at once; a worker whose resolved options changed restarts when idle (saving its KV); nothing else restarts. A file that does not load is refused whole |
| Pick up a rebuilt engine | `flock /tmp/radiance-gpu-experiments.lock nice ninja -C build`, then `curl -X POST localhost:8000/manager/restart` (`?model=NAME` for one) | running workers restart one at a time, each when idle; a stopped model stays stopped |
| Stop one model | `curl -X POST 'localhost:8000/manager/stop?model=kroma'` (or llama-swap's `POST /api/models/unload/kroma`) | SIGTERM: it saves its KV into the hot cache and exits |
| Start one model | `curl -X POST 'localhost:8000/manager/start?model=kroma'` | waits until ready |
| Restart the manager itself | `systemctl restart radiance-manager` (Swift idle) | every worker saves and exits; the hot caches are written to `mem-kv-save-dir`; the next workers adopt them |

A request for a stopped model starts it and is held (up to `hold-timeout-s`, then 503 with
Retry-After). Past a model's limit (`max-queued-requests + max-waiting-requests`) the answer is 429
with Retry-After, as the engine's own would be. The manager never stops a model to make room: the
engines decide that among themselves through the memory board (docs/MEMORY_PRESSURE.md §5).

## The hot cache

Each model's KV saved at a worker's exit is held by the manager in a memory file (`memfd`) and
handed to the next start of that model (`--mem-kv-adopt-fd 3`); the worker saves into a fresh one
(`--mem-kv-save-fd 4`). `/manager/status` shows each model's `hot_cache` (entries, snapshots, size,
resident bytes, age) and the total against `hot-cache-cap-mib`. A worker whose manager is gone at
its exit saves to `mem-kv-save-dir` as before, and every start also adopts from there, so nothing
is lost across a cut-over, a manager restart or a rollback.

## Cut-over and rollback

Cut-over (done 2026-11-15; repeat after a rollback), Swift idle:

```sh
sudo deploy/manager/cutover.sh      # under /tmp/radiance-deploy.lock: key file, --check, units,
                                    # stop+disable llama-swap, enable+start the manager, MCP restart;
                                    # rolls back by itself if /health does not answer in 30 s
```

Rollback, Swift idle:

```sh
sudo deploy/manager/rollback-to-llama-swap.sh   # stop+disable the manager, enable+start llama-swap
                                                # with runtime/llama-swap/active.yaml, MCP restart
```

llama-swap's binary, `runtime/llama-swap/active.yaml` and its unit stay on disk. Its engine command
lines repeat the options that are now in radiance.conf sections (the command line wins, so they
resolve the same; only `--model-meta` pairs of the image models appear twice, which sets the same
values twice). The MCP adapter's unit is ordered after either router and wants neither, since a
`Wants=` would start the other router and the two conflict on :8000.

## What changed for clients

Nothing in the paths, keys, IDs or body formats (docs/MANAGER.md §4). Differences:

- A request for a model that is starting waits and, past `hold-timeout-s`, gets 503 + Retry-After.
- `/v1/images/edits` accepts JSON bodies too (llama-swap answered 400); multipart presets apply.
- `/v1/models` cards are `owned_by: radiance`, aliases and preset IDs carry `parent`.
- Not served: llama-swap's `/ui/`, `/api/performance`, `/metrics` and activity store; each engine's
  `/metrics` is `/upstream/<model>/metrics`.
- Every proxied response carries `X-Radiance-Worker: <served name>`.
