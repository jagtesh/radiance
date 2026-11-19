# radiance manager: deploy and operate

`build/bin/radiance-manager` is the public inference endpoint on **:8000** and the parent of every
radiance engine on this machine. Design: [docs/MANAGER.md](../../docs/MANAGER.md). It replaced
llama-swap on 2026-11-15; llama-swap was removed on 2026-11-16 (tree, unit, scripts, rollback), and
its router tests became `manager/tests/router_ported.rs`. There is no rollback router.

```text
systemd -> radiance-manager.service -> build/bin/radiance-manager   :8000, keys, routing, holds, logs
                                         |-- build/bin/radiance --served-model-name radiance-swift --port 18608 ...
                                         `-- ... one child per model, started on its first request
```

## Files

| What | Where |
| --- | --- |
| Every option: engines (`[global]`, `[text]`, `[image]`, `[model:NAME]`) and the manager (`[manager]`, `[manager:NAME]`) | `radiance.conf` (checked in); defaults and comments in `radiance.defaults.conf` |
| Public IDs besides the models (krea2-<profile>, krea2-edit, qwen-edit, radiance-swift-ftp, -ftp-nothink) | `deploy/manager/routes.toml` |
| API keys (one a line, 0600) | `runtime/manager/api-keys` (not in git) |
| Each engine's self-reported card data (`context_length` on `/v1/models`), kept across restarts | `runtime/manager/model-meta.json` (`model-meta-file`) |
| The Krea LoRA profiles (krea2 re-reads them when they change; `scripts/lora-profile.py` edits them) | `lora-profiles/krea2.json` |
| The manager-worker contract | `core/manager_protocol.h`, mirrored in `manager/src/protocol.rs` |
| Unit | `deploy/manager/radiance-manager.service.in`, filled in by the build (`build/deploy/radiance-manager.service`) |
| Source and tests | `manager/` (Rust, built by `ninja -C build` into `build/bin/radiance-manager`) |

## Everyday operations

```sh
curl -s localhost:8000/health                                   # OK (no key)
curl -s -H "Authorization: Bearer $KEY" localhost:8000/manager/status | python3 -m json.tool
curl -s -H "Authorization: Bearer $KEY" localhost:8000/running   # the running workers
scripts/radiance-capacity.py --brief                             # every model's queue and VRAM (key read from the file)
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
| Stop one model | `curl -X POST 'localhost:8000/manager/stop?model=kroma'` (or `POST /api/models/unload/kroma` with the key) | SIGTERM: it saves its KV into the hot cache and exits |
| Start one model | `curl -X POST 'localhost:8000/manager/start?model=kroma'` | waits until ready |
| Restart the manager itself | `systemctl restart radiance-manager` (Swift idle) | every worker saves and exits; the hot caches are written to `mem-kv-save-dir`; the next workers adopt them |

A request for a stopped model starts it and is held (up to `hold-timeout-s`, then 503 with
Retry-After). Past a model's limit (`max-queued-requests + max-waiting-requests`) the answer is 429
with Retry-After, as the engine's own would be. Memory between the models is the manager's: it
arbitrates each engine's VRAM claim with park orders to the others (it is the only arbiter; its
thresholds are the `mem-*` keys of `[manager]`), owns
Swift's weights' VRAM blocks (`vram-blocks = on`, phase 3e), and under host-RAM pressure takes the
pool's layer copies back and, last, stops an idle model (rung H4; docs/MANAGER.md §12).

## The hot cache

Each model's KV saved at a worker's exit lives in the manager's host-RAM pool: pre-faulted 256 MiB
memfd chunks (20 GiB filled at start in the background, grown ahead by 2 GiB under a 2 GiB
watermark up to 48 GiB, shrunk back toward 20 GiB when host RAM runs short; radiance.conf's
`hot-cache-pool-*`). The same pool holds the parked layers' RAM copies and the host store. At exit the worker asks for
chunks on its control socket and writes its save into them; the next start of that model inherits
them (`--mem-kv-adopt-chunks`). `/manager/status` shows the `pool` and each model's `hot_cache`
(chunks, entries, snapshots, size, age). No room in the pool, or a worker whose manager is gone,
saves to `mem-kv-save-dir` as before, and every start also adopts from there, so nothing is lost
across a manager restart.

## Installing the unit

```sh
ninja -C build install-service
```

It checks `radiance.conf` with the built manager, installs `build/deploy/radiance-manager.service`
(the template with this checkout's paths and ROCm) into `/etc/systemd/system`, reloads systemd and
enables the service. It never restarts it (deploy/manager/install-service.sh); an unchanged unit is
left alone. The binaries are not copied anywhere: the unit runs `build/bin/radiance-manager` in
place, which starts `build/bin/radiance`.

A restart of the manager restarts every engine: run it when Swift is idle, and warm Swift after.

MCP is now a Rust library hosted by this manager at `/mcp`; see [docs/MCP.md](../../docs/MCP.md).
The historical Python adapter mentioned below was removed on 2026-11-16.

## Live cut-over record (2026-11-15)

- 17:24 UTC `deploy/manager/cutover.sh` (since deleted): llama-swap stopped and disabled, the manager started and
  serving in 2.9 s. llama-swap's engines left no save: they were killed by a log line into the
  stopped router's pipe before saving (the reason workers now start with SIGPIPE ignored).
- Checked through :8000: `/health` (loopback and LAN), the 13-ID `/v1/models` (401 without a key),
  Swift non-streaming, SSE and `radiance-swift-ftp-nothink`, a 512² kroma image (11.2 s cold, Swift
  stayed resident), krea2-skye -> krea2 and qwen-edit -> qwen-image (routing only, without loading
  them), `/upstream/radiance-swift/admin/mem` 403, the MCP adapter restarted and healthy (it refuses
  to start when an ID is missing), a client disconnect aborting a generation in the engine
  (`finish=abort` after the client left).
- 17:41 a manager restart onto the final build: Swift saved into the hot cache, the stopping
  manager wrote it to `/dev/shm/radiance-mem/kv`, the next Swift adopted it (1.1 s restart).
- Hot cache, a ~51.6K-token conversation: cold turn 1 TTFT 22.7 s; turn 2 on the never-exited
  Swift (control, twice) TTFT 1.00 s. Forced stop: 5 conversations, 3232 entries, 7 snapshots,
  2.68 GiB saved into the memfd in 1142 ms (3228 entries copied from VRAM), stop 1.7 s. The next
  start adopted it from fd 3 in 2.8 ms; turn 2 restored 51200 tokens (snapshot 58 ms, 1.57 GiB of
  entries 570 ms), engine TTFT 0.95 s, 11.5 s end to end with the 10.6 s start; the reply was
  byte-identical to the control; warm again 0.20 s.
- `systemctl reload radiance-manager` after a `[manager:radiance-swift]` edit: applied, "restart
  when idle: none", Swift's pid unchanged.
- Seen while the Stage 6 agent alternated Swift, krea2 and qwen-edit: the kernel OOM killer took
  krea2 once (host RAM; the manager restarted it on demand), and a Swift restore of 15.8 GiB of
  parked layers looped on a claim that never planned over the idle image engines (engine
  arbitration, handed to that work; a `POST /manager/stop?model=krea2` unblocked it).

- 18:07 protocol 2 (the hot cache's pool) by a manager restart, Swift idle: the old Swift saved its
  2.68 GiB into a fresh memfd in 1613 ms (1.66 GiB/s; that is the fresh-page baseline), the new
  manager listened at once and pre-faulted its 10 GiB pool in the background in 1.76 s
  (5.7 GiB/s).
- The same 2.68 GiB (3233 entries, 7 snapshots, nothing copied from VRAM) saved into 11 pre-faulted
  chunks in 878 ms (**3.05 GiB/s, 1.84x**), stop 1.4 s; adopted from the 11 chunks in 3.0 ms; the
  restored turn (snapshot 64 ms, 1.57 GiB of entries 625 ms) had an engine TTFT of 1.01 s, 5.3 s
  end to end with the 4.3 s start, byte-identical to the never-exited control; warm 0.19 s. The
  save's own time is now mostly the per-entry checksum and copy out of pinned host slots.
- The pool's options are read at the manager's start: a change to them takes a manager restart
  (reload applies the rest).

## What changed for clients

Nothing in the paths, keys, IDs or body formats changed at the cut-over (docs/MANAGER.md §4).
Differences from llama-swap:

- A request for a model that is starting waits and, past `hold-timeout-s`, gets 503 + Retry-After.
- `/v1/images/edits` accepts JSON bodies too (llama-swap answered 400); multipart presets apply.
- `/v1/models` cards are `owned_by: radiance`, aliases and preset IDs carry `parent`; once a model
  has run, its card (and its aliases' and presets') carries `context_length`, the engine's own
  `max_model_len`, kept in `model-meta-file` across manager restarts, as llama-swap did.
- Not served: llama-swap's `/ui/`, `/api/performance`, `/metrics` and activity store; each engine's
  `/metrics` is `/upstream/<model>/metrics`.
- Every proxied response carries `X-Radiance-Worker: <served name>`.
