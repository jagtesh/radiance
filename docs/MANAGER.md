# radiance manager

`radiance-manager` is the one supervising process in front of every radiance engine on this
machine. It replaces llama-swap: it listens on :8000, authenticates, maps public model IDs to
engines, starts an engine (a *worker*) on its first request, holds requests while that worker
starts, proxies to it, keeps its logs, and owns the RAM that carries a worker's KV cache across
its exit. systemd supervises only the manager.

Status: phase 1 (this design) and phase 2 (the build) are in the tree, and the manager has served
:8000 since 2026-11-15 17:24 UTC; phase 3 (arbitration moving
from the memory board into the manager) is designed below and not built. The deploy runbook is
[deploy/manager/README.md](../deploy/manager/README.md).

## 1. Why replace llama-swap

llama-swap was built to start and stop whole processes and to keep a matrix of which may be
resident together. Radiance now decides memory, queueing and admission itself
([MEMORY_PRESSURE.md](MEMORY_PRESSURE.md) Stages 4/5, "saved KV across exit"; the boundary
section of llama-swap's README, removed with it on 2026-11-16). What remained in the
router was routing, keys, aliases, parameter sets, starting engines and logs, plus three things it
does badly for us:

- a request for an engine that is starting or restoring is either forwarded blindly or refused
  429 past `concurrencyLimit`; nothing holds it with a bound and a 503 + Retry-After;
- a reload restarts every engine, unchanged or not, and loses their KV;
- an engine's saved KV lives in a tmpfs file written at ~1.9 GiB/s, owned by nobody once the
  engine is gone; the router cannot hand it to the next engine.

The configuration is also split three ways (radiance.conf, the llama-swap profiles, the
generated `active.yaml` with its `concurrencyLimit` arithmetic). The manager reads radiance.conf
only.

## 2. Shape

```text
systemd -> radiance-manager.service
             `-- build/bin/radiance-manager            :8000 (0.0.0.0), keys, routing, hold, logs
                   |-- build/bin/radiance --served-model-name radiance-swift --port 18600 ...
                   |-- build/bin/radiance --served-model-name kroma --port 18601 ...
                   `-- ...                              (127.0.0.1 only; started on demand)
```

- **Two binaries, one tree, one build.** The manager is written in Rust (`manager/`, a cargo
  workspace at the repository root: tokio and hyper for HTTP, serde for JSON, rustix for memfd,
  prctl and descriptors). It is a new, network-facing, concurrency-heavy component with no GPU
  code, which is where Rust is strongest; the engine stays C++. `ninja -C build` builds both: a
  CMake custom target runs `cargo build --locked --release` and puts
  `build/bin/radiance-manager` next to `build/bin/radiance`. Crates are pinned in
  `manager/Cargo.lock` (committed). Production runs both from `build/` only, never a copy.
  `radiance-manager [--config PATH] [--print-config] [--check]`; `--check` parses the
  configuration, resolves every worker's options through the engine and exits. The manager execs
  workers from `<root>/build/bin/radiance` (the `radiance` beside its own executable) with
  `RADIANCE_HOME=<root>/build/radiance_home`, so a worker started after a rebuild runs the new
  build.
- **Workers are child processes, not threads.** Crash isolation, and a process exit is the only
  VRAM release this card's driver always gets right (MEMORY_PRESSURE.md Stage 5 notes). Each
  worker gets `PR_SET_PDEATHSIG(SIGTERM)` and checks `getppid()` after setting it (the race where
  the manager died between fork and prctl). PDEATHSIG fires when the *forking thread* exits, so
  every fork happens on the manager's one long-lived supervisor thread, never on a request thread.
- **Ports.** The manager listens on `listen` (`0.0.0.0:8000`). Workers listen on `127.0.0.1`
  ports from `worker-port-base` (18600) upward: each model has a stable slot (its order in the
  registry); if that port is taken at start, the next free one in `[base, base + 256)` is used.
- **Logs.** Each worker's stdout and stderr are pipes the manager reads line by line and writes
  to its own stdout as `[model] line`, so `journalctl -u radiance-manager` holds every engine's
  output with a per-model prefix; the manager's own lines carry `[manager]`. The last
  `log-ring-lines` lines are also kept in memory for `/logs` (section 6).
- **No wrapper between manager and engine.** The manager execs `radiance` directly; there is no
  launcher script or Python layer.

### 2.1 The manager-worker contract and the handshake

Two binaries can drift; the drift that matters is the protocol between them. It is written down
in one versioned place, `core/manager_protocol.h` (`RAD_MANAGER_PROTOCOL_VERSION`), as plain
`#define`s:

- the worker command line the manager writes (`--config`, `--served-model-name`, `--host`,
  `--port`, `--mem-kv-hot-cache`, `--mem-kv-adopt-chunks`, `--mem-kv-chunk-mib`), and
  `--print-config`, which the manager runs to resolve a worker's options;
- the descriptors a worker inherits: the control socket (5, a unix socketpair: `ASK <id> kv|layers
  <bytes>` -> `ALIVE <id> <n> <chunk_bytes>` with n pool chunks by `SCM_RIGHTS`, and the manager's
  `RECLAIM <id> layers` -> `RECLAIMED <id> <bytes>`; phase 3's event stream next) and the last
  save's pool chunks (10, 11, ...);
- the worker routes the manager calls (`/health`) and the prefix it never proxies (`/admin/`);
- the hot cache's save header layout (magic, version, field offsets, the checksum's test vectors)
  that the manager reads itself.

Each side tests it: the engine with `static_assert`s on `FileHeader` (core/mempress/kvsave.cpp)
and `tests/manager_protocol_test.cpp` (every flag parses, the checksum vectors, the memory-file
save and adoption, a golden save at `tests/data/kvsave/hotcache-v2.rkv`, written through 16 KiB chunks); the manager with a
hand-written mirror (`manager/src/protocol.rs`) whose test parses the header and fails on any
difference, and reads the same golden save with its own header reader.

**Handshake.** At startup and at every reload the manager runs `build/bin/radiance
--protocol-version` (answered before any configuration is read) and refuses to start workers whose
build answers anything else: requests get 503 naming both versions, the log says to rebuild, and
`/manager/status` shows it. A rebuilt engine with a new protocol is therefore never started by an
old manager.

## 3. Configuration: one file

Everything is in `radiance.conf`, checked in. Engines read the sections they always read
(`[global]`, `[text]`/`[image]`, `[model:NAME]`) and ignore the rest; the manager reads two more:

| Section | Who reads it | What |
| --- | --- | --- |
| `[global]`, `[text]`, `[image]` | every engine | engine options, as today |
| `[model:NAME]` | the engine started with `--served-model-name NAME`; **the manager's registry** | that engine's options. Every `[model:NAME]` section is a model the manager serves (unless its `[manager:NAME]` says `enabled = off`) |
| `[manager]` | the manager | listen address, key file, timeouts, hot cache, logs (section 3.1) |
| `[manager:NAME]` | the manager | per-model routing: aliases, listing, capabilities, a fixed limit (section 3.2) |

What the llama-swap profiles carried as router-owned engine flags (`--max-num-seqs`,
`--max-queued-requests`, `--busy-prefill-chunk`, `--prefill-interleave`, `--gpu-headroom-mib`,
`--critic-concurrency`, and for image models their whole command line) moves into the model's
`[model:NAME]` section: these are engine options and the engine reads them. The worker's
command line is only what the manager owns:

```text
build/bin/radiance --config /opt/radiance/radiance.conf --served-model-name NAME
                   --host 127.0.0.1 --port P
                   [--mem-kv-adopt-fd 3 --mem-kv-save-fd 4 --mem-kv-save-fd-cap-mib N]   (hot cache)
```

The manager computes each worker's limit from the same resolution the worker will do: it runs
`radiance <worker command line> --print-config` and reads the resolved table, so a typo in
`[model:NAME]` fails `radiance-manager --check` and the reload, not the worker's start, and
`max-queued-requests + max-waiting-requests` is read from the resolved options rather than
recomputed by a script. llama-swap's profile scripts and its generated `active.yaml` were removed
with it on 2026-11-16.

The public IDs besides the models (aliases, parameter sets, one ID per LoRA profile) live in
`routes.toml`, named by `routes` in `[manager]` (section 3.2). API keys are secrets, so they
are not in the checked-in file: `api-keys-file` names a file (one key per line, mode 0600,
`runtime/manager/api-keys`, outside version control).

### 3.1 `[manager]` options

Every option has a built-in default and a comment; `radiance-manager --print-config` prints each
with its value and source, and `radiance.defaults.conf` lists them under `[manager]` (written by
`scripts/gen-defaults-conf.py` from `radiance-manager --print-defaults`; the manager's tests fail
when that section drifts from its option table).

| Option | Default | What |
| --- | --- | --- |
| `listen` | 0.0.0.0:8000 | address:port the manager serves (clients, keys, routing) |
| `api-keys-file` | (none) | one API key per line (mode 0600, outside version control); empty: no key needed. Sent as Authorization: Bearer, x-api-key or a Basic password |
| `routes` | (none) | TOML file of the public IDs besides the models (`routes.toml`, below): each `[ID]` names its model, the request fields it sets and its `/v1/models` text; an ID with `{profile}` and `for-each = "lora-profile"` is one per LoRA profile of its model |
| `worker-binary` | (none) | the engine the workers run; empty: the radiance beside this executable (build/bin/radiance) |
| `radiance-home` | (none) | RADIANCE_HOME of the workers; empty: radiance_home beside bin/ (build/radiance_home) |
| `worker-port-base` | 18600 | first loopback port for workers; each model has a slot from here, the next free port if it is taken |
| `worker-start-timeout-s` | 600 | a start that has not answered /health 200 by then is killed and counted failed |
| `worker-stop-timeout-s` | 45 | SIGTERM, then SIGKILL after this long (the KV save is bounded by mem-kv-save-budget-ms) |
| `worker-health-poll-ms` | 250 | readiness poll of a starting worker's /health |
| `hold-timeout-s` | 300 | how long a request waits for its worker to become ready before 503 with Retry-After |
| `retry-after-s` | 5 | Retry-After of a 503 from the manager (a worker starting, failed or unavailable) |
| `retry-after-429-s` | 1 | Retry-After of the manager's own 429 (a worker's limit reached) |
| `start-failure-backoff-s` | 10 | after a failed start, requests for that worker get 503 at once for this long |
| `max-body-mib` | 64 | the largest request body, multipart image edits included (413 past it) |
| `max-connections` | 1024 | client connections served at once; more wait in the listen backlog |
| `client-header-timeout-s` | 60 | silence allowed while a request's head is read, and a keep-alive connection's idle time |
| `hot-cache` | on | a manager-held memory file per model carries the KV a worker saves at exit to its next start (docs/MANAGER.md §7); off: the directories |
| `hot-cache-cap-mib` | 16384 | all models' hot caches together; a worker's save is capped at what the others leave |
| `hot-cache-pool-chunk-mib` | 256 | the host-RAM pool's chunk: one pre-faulted memory file; a save gets as many as it needs (at most 250) |
| `hot-cache-pool-initial-mib` | 20480 | pool size filled and pre-faulted in the background at manager start, and kept under host pressure |
| `hot-cache-pool-grow-watermark-mib` | 2048 | the pool grows when its free pre-faulted space falls below this |
| `hot-cache-pool-grow-step-mib` | 2048 | how much the pool grows at a time, pre-faulted in the background |
| `hot-cache-pool-max-mib` | 49152 | the pool never grows past this |
| `hot-cache-pool-shrink-below-mib` | 8192 | MemAvailable less mem-host-reserve-mib under this: free chunks are released, the longest unused first, then the layer copies still needed; growth leaves this much |
| `hot-cache-pool-check-ms` | 250 | how often the pool re-faults returned chunks, grows and shrinks (an engine can take gigabytes of host RAM within a second) |
| `hot-cache-pool-grow-room-mib` | 4096 | the pool grows only while this much room would be left beyond `hot-cache-pool-shrink-below-mib`, so an engine's host claim does not at once take back what the pool just took |
| `hot-cache-pool-regrow-hold-s` | 60 | after host pressure took anything back from the pool, it does not grow for this long |
| `vram-blocks` | off | phase 3e: workers started with `mem-vram-blocks` back their weights pool with VRAM blocks the manager owns, so a restart finds its weights on the card (§12) |
| `persist-on-shutdown` | on | at the manager's own stop, each hot cache is written to mem-kv-save-dir as a save file the next workers adopt |
| `mem-vram-reserve-mib`, `mem-watermark-fraction`, `mem-vram-watermark-floor-mib`, `mem-slack-fraction`, `mem-slack-cap-mib`, `mem-hold-min-ms`, `mem-hold-restore-multiple`, `mem-score-epsilon-ms`, `mem-arbitration-rounds`, `mem-park-deadline-ms`, `mem-credit-wait-multiple`, `mem-credit-wait-extra-ms`, `mem-exit-wait-ms`, `mem-yield-after-ms`, `mem-arbiter-poll-ms`, `mem-report-wait-ms`, `mem-grant-settle-ms`, `mem-free-poll-ms`, `mem-pressure-poll-ms` | 256, 0.03, 512, 0.5, 256, 2000, 4, 50, 5, 4000, 4, 2000, 30000, 0, 250, 750, 20, 50, 250 | the arbitration's thresholds (§14): the manager owns every one; an engine refuses them by name |
| `log-ring-lines` | 4000 | worker log lines kept in memory for /logs and /logs/stream |
| `admin-loopback-only` | on | /manager/* changes (reload, restart, start, stop) only from a loopback peer |

### 3.2 `[manager:NAME]` options

| Option | Default | What |
| --- | --- | --- |
| `enabled` | on | off: not served (the `[model:NAME]` section stays for a hand start) |
| `listed` | on | in `/v1/models` |
| `capabilities-in`, `capabilities-out` | (none) | what `/v1/models` reports (`text,image` / `image`) |
| `display-name`, `description` | (none) | `/v1/models` `name` and `description` |
| `max-in-flight` | 0 | requests passed through at once; 0 = the worker's `max-queued-requests + max-waiting-requests` |
| `preload` | off | start at manager start instead of on the first request |
| `start-requests` | on | off: a request never starts this worker (only `/manager/start`); for a model that must never evict another by accident |
| `high-quality` | (none) | a served model that MCP image tool calls with `quality: "high"` go to instead (never an HTTP field), the route's fields applied (section 3.3); it is never listed and must read this model's LoRA profiles |

`routes.toml` (`manager/src/routes_file.rs`) holds every public ID that is not a
model's own name, one table an ID, in the order `/v1/models` lists them (after the models):

```toml
[krea2-edit]
model = "krea2"                          # the served model it goes to
name = "Krea 2 Identity Edit"            # /v1/models name and description
description = "..."
set = { mode = "identity_edit" }         # fields replaced in the request (objects whole)
defaults = { lora_profile = "skye" }     # fields set only when the request lacks them
# listed = false                         # routed, but not in /v1/models or the MCP catalogue

[qwen-edit]                              # neither set nor defaults: an alias
model = "qwen-image"

["krea2-{profile}"]                      # one ID per LoRA profile of krea2
model = "krea2"
for-each = "lora-profile"
skip = ["default", "base", "edit"]
name = "Krea 2 · {profile}"
defaults = { lora_profile = "{profile}" }
```

`set` and `defaults` apply to a JSON body as llama-swap's `setParamsByID` did (a `defaults` key is
its `key?`); for a multipart body (an image edit) scalar fields are applied to the form the same way.
A preset can use `set.model` to pass a text adapter's name to the worker selected by the route's
top-level `model`.
A route with `for-each = "lora-profile"` reads the profiles the engine reads (the `[MODEL:PROFILE]`
sections of the `lora.conf` its `lora-conf` names, `core/gen/lora_conf.h`) and substitutes `{profile}` in the ID,
`name`, `description` and every string in `set` and `defaults`. A profile whose LoRA file is not
in the model's `lora-dir` is left out with a warning (`--check` prints it, a start or reload logs
it), since the engine could not serve it; anything else wrong in the file (an unknown key, a model
that is not served, an ID twice, a `skip` naming no profile) refuses the configuration. A model's
own card text stays in its `[manager:NAME]` (`display-name`, `description`, capabilities); a route
shows its model's capabilities and its own name and description. `--print-config` lists each route
with the fields it sets.

### 3.3 A high-quality variant

A model may have a second container that is closer to the unquantised model and needs more VRAM
(Krea 2's 8-bit `krea2-edit-iq8r256.rad` beside the 4-bit default). It is served as its own model,
with its own worker, started on demand and arbitrated like any other, but it adds no public ID: an
MCP image tool call reaches it by asking for quality, so every route of the model (each LoRA
profile's, each size's) works at high quality without a twin.

```ini
[manager:krea2]
high-quality = krea2-hq

[model:krea2-hq]
use = image
use = model:krea2                  # krea2's options; its own `use` is not followed, so [image] is named
model = models/krea2/krea2-edit-iq8r256.rad
lora-conf-model = krea2            # krea2's lora.conf sections
```

- **Its options.** `use` may name another model's section: the engine applies `[global]`, then the
  sections the `use` lines name in order, then the model's own, the last value winning
  (core/config.cpp load_config_file), so the variant writes only what differs. The manager reads
  engine options in the same order.
- **Its LoRA profiles.** lora.conf's sections are keyed by the served name. The engine option
  `lora-conf-model = krea2` makes the variant read `[krea2]` and `[krea2:PROFILE]`, and the
  manager reads the same for its routes and experiments. The configuration is refused when the
  variant would not read the same file, `lora-dir` and sections as its model, since a route's
  `lora_profile` must mean the same on both.
- **Selection: the MCP tools only.** `generate_image` and `edit_image` take an optional `quality`
  argument (`"standard"` or `"high"`), shown only when a listed ID has a variant and naming those
  IDs; it says the variant is slower to start and may displace other models. `"high"` on such an
  ID travels to the routing as a flag of the in-process call (`radiance_mcp::Inference::
  high_quality`, then `server::inference_body`'s `high`), never as a body field. After the route's
  `set` and `defaults` are applied, the flag moves the request to the model's `high-quality`
  worker, with `model` in the body renamed to it and everything else as the route made it:
  `krea2-skye` with quality high is krea2-hq with the skye stack. `"high"` on a model without a
  variant is served as standard.
- **Not HTTP.** The HTTP entry point always passes the flag as false, so nothing a client sends
  can select the variant. A body's or a form's `quality` is OpenAI's field (auto, low, medium,
  high, standard, hd; the engine reads high as the full step count) and reaches the model's own
  worker as it did before: HTTP clients send it without meaning the 8-bit container. The same
  holds for a route's `set = { quality = "high" }`; there is no route key for the variant. A field
  posing as the flag (`_high_quality`, the MCP job record's private note of the argument, which
  the MCP layer takes out before dispatch) is only a body field to the routing and selects nothing.
- **Listing.** The variant is never in `/v1/models` or the MCP tools (`listed` is forced off; an
  explicit `listed = on` is refused) and `for-each = "lora-profile"` routes stay the model's.
  Its exact ID still routes, for testing.
- **Mistakes refuse the configuration**: `high-quality` naming no served model (or a disabled
  one), the model itself, or a model that has a variant of its own; a variant that does not share
  its model's LoRA profiles.

### Swift Pi

`radiance-swift-pi` uses the same worker and base weights as `radiance-swift`, with the
[harness-hub Pi adapter](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted#thinking)
loaded at rank 32. The adapter is installed under `models/loras/qwen3.8-27b-pi-adapted`
from revision `41396a9f14d9c1a1bf5bee4fb89e9dddadaeae7e`. In Pi, set `api` to
`openai-completions` and the model ID to `radiance-swift-pi`. The route forces thinking off.

Swift's hybrid prefix cache restores both attention KV and a recurrent-state checkpoint. The
worker keeps 24 checkpoint slots shared by Swift and Swift Pi, with cached prefixes keyed by
adapter. To measure reuse, compare turn two's attention-cache and linear-checkpoint hits with
turn one's. The engine currently skips saving the worker's cache at exit when any LoRA has
been loaded.

## 4. API surface

Inventory of what reaches :8000 today: the clients in this repository (MCP, scripts,
tests, Mac-side configs), the docs, and llama-swap's activity store (5,820 requests since
2026-10: `/v1/chat/completions` JSON and SSE, `/v1/images/generations`, `/v1/images/edits`
multipart, `/v1/responses`, `/v1/messages`). See section 4.1 for who uses what.

| Route | Auth | Model from | What the manager does |
| --- | --- | --- | --- |
| `GET /health` | no | - | 200 `OK` from the manager itself (router health, as llama-swap) |
| `GET /v1/models`, `GET /v1/models/{id}` | key | - | the registry: the models, then `routes.toml`'s IDs in its order, with `owned_by`, `created`, `capabilities`, `name`/`description`, and `context_length` once the model has run (the engine's `max_model_len`, read from its own `/v1/models` when it becomes ready and kept in `model-meta-file`); no worker is started |
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/embeddings`, `/v1/images/generations`, `/v1/audio/*`, `/v1/videos` | key | JSON `model` | resolve the worker, set `model` to its served name, apply any preset, pass through |
| `POST /v1/images/edits`, any multipart POST | key | form field `model` | the same; the multipart body is passed through byte for byte except the `model` field (rewritten when it is an alias) and preset fields. JSON edits (`images` as data URLs) work here too: llama-swap refused them |
| `ANY /upstream/{id}/{path}` | key | path | to the worker's `/{path}`; aliases and preset IDs name their worker (no preset applied). A stopped worker is started, except for `/server_info`, `/internal/critic/*` and static-file paths, which answer 409 (llama-swap's `ignorePaths`) |
| `/upstream/{id}/admin/*`, `/admin/*` | - | - | 403, never proxied: workers' `/admin/*` are loopback control endpoints of the memory manager |
| `GET /running` | key | - | llama-swap's shape: `{"running":[{"model","state","cmd","proxy","ttl"}]}` |
| `POST /unload`, `GET /api/models/unload`, `POST /api/models/unload/{id}` | key | - | stop workers (SIGTERM: they save KV first) |
| `GET /logs`, `GET /logs/stream`, `/logs/stream/upstream`, `/logs/stream/{id}` | key | - | recent worker lines, and a live text stream (replaces llama-swap's log buffer) |
| `GET /manager/status` | key | - | per-worker state (section 9) |
| `GET /metrics` | key | - | the manager's Prometheus series (section 10) |
| `POST /manager/reload`, `POST /manager/restart[?model=]`, `POST /manager/start?model=`, `POST /manager/stop?model=` | loopback | - | section 8 |
| `OPTIONS *` | no | - | 204 with permissive CORS headers |
| other | key | - | 404 |

Pass-through rules:

- Request headers go through except hop-by-hop ones (`Connection`, `Keep-Alive`,
  `Transfer-Encoding`, `TE`, `Upgrade`, `Proxy-*`) and `Authorization`/`x-api-key` (workers have
  no key). `X-Forwarded-For` is set to the client's address, which also keeps every worker's
  loopback-only guard closed for proxied requests (as with llama-swap).
- The upstream connection is one per request (`Connection: close` on loopback), so the response
  ends at EOF and its body is relayed verbatim: a chunked SSE stream stays chunked, byte for byte,
  flushed as it arrives.
- **Client disconnect propagates.** While waiting for and relaying the response, the manager polls
  the client socket for hang-up (`POLLRDHUP`); when the client is gone it closes the upstream
  socket, which the engine sees as a cancellation (spec §14) and stops generating. The same holds
  for a held request: a client that leaves while its worker starts is dropped from the hold.
  Protocol 11 adds `CLAIM_REQUEST` for request-owned restores, KV growth and runtime LoRA work.
  The manager captures PID, deadline and HTTP-demand generation when the claim arrives. Losing
  the last HTTP lease cancels active or queued claims; a new request cannot revive an old
  generation. Other live requests retain a shared restore. Cancellation clears peer yields and
  never issues a late VRAM grant for an abandoned wait. Startup/preload claims remain independent.
  Upstream tasks are owned before headers arrive as well as while response bodies stream, so a
  dropped handler cannot leave the worker running. Already-issued GPU copies/park transactions
  finish at a safe boundary; the worker process is not killed to cancel one request. Durable MCP
  background jobs retain their own backend HTTP lease until completion, as their API specifies.
- **Large bodies.** A body up to `max-body-mib` is read whole (Content-Length or chunked) before
  it is forwarded, so the model can be read from it; 413 past that. Today's largest are multipart
  edits with two 1536² references (~10-20 MB).
- Responses keep their status, headers and body. The manager adds nothing but
  `X-Radiance-Worker: NAME` and, on its own refusals, `Retry-After`.

### 4.1 Who uses what

From the repository inventory (key values never printed). Every in-repo client sends
`Authorization: Bearer`; `x-api-key` is accepted too, for Anthropic-style clients.

| Client | Routes | Depends on |
| --- | --- | --- |
| Native MCP (`mcp/`, `manager/src/mcp.rs`; [MCP.md](MCP.md)) | `/mcp` on this manager; image tools dispatch through the same inference routing/admission as the native image APIs | Current served IDs, aliases, presets and capabilities supply tool schemas. Same manager keys. No separate process or workflow catalog. |
| Chat scripts (`kv-multiturn-recall.py`, `benchmark-text-concurrency.py` SSE, LAN experiments on 192.168.2.191:8000; `smoke-llama-swap.py` and `coupling_batch.py` were removed) | `POST /v1/chat/completions` (JSON, SSE to `[DONE]`) | `/health` answering exactly `OK` |
| `scripts/lora-profile.py`, `validate-budget-contention.py` | `POST /api/models/unload/<id>`, image routes | the unload stopping the named process |
| `tests/inference/test_matrix.py`, `test_radiance_metadata.py` (llama-swap's own tests; ported to `manager/tests/router_ported.rs` and removed) | `/running`, `/v1/models`, image routes | `{"running":[{"model"}]}`; `model` rewritten to the served name; 429 + Retry-After past the limit; a model card's `context_length` once the engine has reported it |
| Docs only | `/upstream/<id>/health|server_info|capacity`, `/upstream/<id>/v1/images/edits` (JSON), `/v1/responses`, `/v1/messages`, `/logs/stream/upstream`, `/api/performance`, `/metrics`, `/ui/` | - |

Not carried over: `/api/performance`, `/metrics` (llama-swap's own; each engine has `/metrics`,
reachable as `/upstream/<id>/metrics`), `/ui/`, the activity store. No client in the repository
uses them. The stale fork routes (`/encode`, `/vae` on :8000) were already gone under upstream llama-swap.

### 4.2 LiteLLM compatibility

The LiteLLM-compatible routes in `manager/src/litellm.rs` use the manager API key.
For OpenClient, set the server base URL to the Radiance endpoint with a `/v1` suffix.

| Route | Behavior |
| --- | --- |
| `GET /model/info`, `GET /v1/model/info` | Reports modes, vision support and output modalities for the listed model IDs. Dedicated generators use `image_generation`. Set `supports-function-calling` in `[manager:NAME]` for chat models that support tools. |
| `GET /v1/mcp/server` | Lists Radiance Image when MCP is enabled. Also accepts the `/v1/v1/mcp/server` URL produced by OpenClient. |
| `GET /mcp-rest/tools/list`, `POST /mcp-rest/tools/call` | Lists and calls the existing image tools through server ID `radiance-image`. Both routes also accept a `/v1` prefix. |

Model and tool discovery read the current registry without starting a worker.
Edit-only presets use `image_generation` with image input so OpenClient can offer
its editing flow. Their `supported_endpoints` lists only `/v1/images/edits`.

## 5. Starting on demand and holding requests

Per worker the manager keeps a state: `stopped`, `starting`, `ready`, `stopping`, `failed`.

- A request for a `stopped` worker starts it and waits; one for a `starting` worker waits; one for
  a `stopping` worker (a reload, a restart, an unload) waits for the stop and then the start.
- The wait is bounded by `hold-timeout-s` (300). On timeout, or when the start fails, the request
  gets **503 with `Retry-After: retry-after-s`** and a JSON error naming the worker and the reason
  (`starting`, `start failed: <last log line>`), instead of llama-swap's 429 or a hang.
- Held requests count against the worker's limit, so the hold is bounded by the same number the
  engine's own FIFO is. The 1st..limit-th request in flight is passed through; the next gets 429
  with `Retry-After: 1`, as the engine itself would answer.
- A worker that exits on its own (the memory board's rung 4, a crash) becomes `stopped`; its next
  request starts it again. Requests in flight on a crashed worker get the upstream error the
  proxy sees (502 with the exit status in the body); held ones are carried over to the new start.
- After a failed start, `start-failure-backoff-s` of immediate 503s keeps a broken configuration
  from restarting in a loop.
- **The manager never evicts by itself in v1.** It starts what is asked for; the engines decide
  among themselves through the board which idle engine parks or exits (MEMORY_PRESSURE.md §5).
  Phase 3 (section 12) moves that decision into the manager.

Readiness is the worker's `GET /health` answering 200, polled every `worker-health-poll-ms`, as
llama-swap's `checkEndpoint`. A worker that exits while starting fails the start at once.

## 6. Concurrency

The manager passes requests through up to the worker's limit, `max-queued-requests +
max-waiting-requests` from its resolved options (Swift 24 + 32 = 56, Krea and kroma 4 + 32 = 36,
the others 32 + 32 = 64), or `max-in-flight` when set. It does not serialise or queue ahead of the
engine: the engine's FIFO orders them and answers 429 past its own bound, which the manager
returns unchanged. Image workers render one at a time because their engines do (`max-num-seqs 1`);
the manager need not know. Requests on an alias or a preset ID count against the worker they
reach.

## 7. The hot cache: manager-owned KV across a worker's exit

Today (O-9) an exiting engine writes its idle KV to a save file in `/dev/shm` (or on disk) and the
next start adopts it. Measured live: ~1.9 GiB/s to tmpfs, ~1.3 GiB/s to disk, so an 8 s budget
saves ~10-15 GiB at best, and the file belongs to nobody once the engine is gone.

**Design (protocol 1, superseded by the pool of §7.1 in protocol 2; the life cycle is the same).**
The manager owns one anonymous memory file (`memfd_create`) per model:

1. At a worker's start the manager passes two descriptors: the model's last complete save
   (`--mem-kv-adopt-fd 3`, possibly empty) and a fresh memfd to save into
   (`--mem-kv-save-fd 4`), plus `--mem-kv-save-fd-cap-mib`: `hot-cache-cap-mib` less what the
   other models' hot caches hold.
2. The worker adopts from fd 3 exactly as from a file: same format, same checks (header,
   lineage, layout, per-record checksums), records read on demand, and a loaded record's pages
   punched out of the memfd at once (`FALLOC_FL_PUNCH_HOLE`), so RAM is not held twice.
3. At exit the worker writes its save into fd 4 instead of a directory: same records, index and
   header, the header written last; no rename. Its room is the smaller of the cap and host RAM
   available beyond `mem-host-reserve-mib` (the same rule as the tmpfs save; host RAM is 62 GiB
   with swap usually full). Records are written with `pwrite` straight from the pinned host-store
   slot (no staging copy).
4. After the worker has exited, the manager reads fd 4's header itself (magic, version, header
   checksum, served name; the layout is in the contract, section 2.1). Complete: fd 4 becomes the model's adopt fd and the old one is closed
   (its remaining pages are freed). Not complete (a crash, a kill, nothing cached): fd 4 is
   closed and the old adopt fd is kept; records the dead worker had already loaded read back as
   holes, fail their checksum and re-prefill, as a corrupt record does today. A save the manager
   refused chunks for went to the directories and is newer: the old adopt is dropped at that exit
   (kept, it was persisted at the manager's stop under a newer name and shadowed the directory's
   save, 15 Nov). A persisted save is named by its own creation time, not the persist's.
5. **Only on a living manager's word.** A save goes into fd 4 only when the manager says it is
   alive on the control socket (fd 5): it writes `STOP` before its own SIGTERM, and a worker that
   leaves on its own (an exit order from the memory board) writes `ASK` and gets `ALIVE` within a
   second. A hang-up or no answer means the manager is gone or dying, and the save goes to the
   directories. The parent pid cannot decide this: PDEATHSIG fires when the manager's forking thread
   dies, while its other threads still hold the pid, and a SIGKILLed manager took over 500 ms to be
   gone under load (the `a_crashed_manager` test). Workers also start with SIGPIPE ignored: at the
   cut-over, llama-swap's engines were killed by a log line into the stopped router's pipe before
   they could save.
6. The file path stays as the fallback: `hot-cache = off`, a worker started by hand, or a worker
   whose manager is gone at its exit (it compares `getppid()` with the one it started under)
   saves to `mem-kv-save-dir` as before. A worker adopts from fd 3 and from the directories, so
   the first start after the cut-over adopts the files llama-swap's engines left.

Gains over the file: the cache survives a *crash* of the worker that adopted it (the manager
still holds the unloaded records; today the unlinked file dies with the process); the RAM is
counted and capped in one place (`/manager/status` shows each memfd's resident bytes); the
manager can persist it at its own stop; and no tmpfs file is left behind by anyone.

**Speed, measured on this host** (2 GiB, 0.5 MiB records, scratch benchmark):

| Path | GiB/s |
| --- | --- |
| today: checksum + copy into an 8 MiB staging buffer + `pwrite` to tmpfs/memfd | 2.96 |
| `pwrite` straight from the source, no staging | 2.85-3.7 |
| `mmap` of the memfd, copy into fresh pages (page faults) | 1.90 |
| `fallocate` + `MAP_POPULATE` first, then copy | 1.74 |
| rewrite of pages already allocated in the memfd | 7.0 |
| copy between anonymous buffers | 7.2 |

Live (2026-11-15, Swift through the manager): a save of 5 conversations, 3232 entries and 7
snapshots, 2.68 GiB, went into the memfd in 1142 ms with 3228 of the entries copied out of VRAM
first (2.35 GiB/s all in, against 1.9 GiB/s for the tmpfs file); the next start adopted it in
2.8 ms and a turn restored 51200 tokens with an engine TTFT of 0.95 s, byte-identical to the
never-exited control (deploy/manager/README.md, live record).

The limit is the kernel allocating and zeroing fresh shmem pages (~3.5 GiB/s, and it does not
scale with threads here: 3.68 / 3.46 / 3.42 / 3.23 GiB/s for 1/2/4/8 writers), not the copy. So
"copy device to host straight into the mapped memfd" does not beat `pwrite`: mapping is slower,
and registering the mapping for DMA costs 0.25-2 s/GiB of pinning, more than the page allocation
it would save. v1 therefore writes with `pwrite` from the pinned slots, without the staging copy;
the copy out of VRAM (~20 GiB/s) stays on the existing TierExec path. The remaining step up
(~7 GiB/s) needs pages that are already allocated:

- **Not built, option for later:** keep a retired memfd's pages (instead of closing it) as the
  next save's target, so the next save rewrites allocated pages. That holds RAM while the worker
  runs, which this host cannot spare in general; a `hot-cache-keep-pages-mib` budget could allow
  it for Swift alone.
- **Not built, larger:** back the worker's host store segments (the parked KV) with the memfd
  itself, so parked KV is already in the manager's RAM and the save only writes back resident
  entries and the index. That changes the host store's segment life cycle (pinning, idle unpin)
  and is a phase-3 item.

### 7.1 The pool: the manager as a host-RAM allocator (protocol 2)

Fresh shmem pages cap a save at ~3.6 GiB/s; pages that already exist take ~6.8 GiB/s (measured:
256 MiB memfds, 0.5 MiB records, `fallocate` pre-faulting at ~6 GiB/s, refaulting 2 GiB of punched
holes in 0.36 s). So the manager pre-faults the RAM before a save needs it.

- **Chunks.** The pool is a set of memfds of `hot-cache-pool-chunk-mib` (256 MiB), each sized
  with `ftruncate` and fully allocated with `fallocate`. Huge pages (16 Nov): `fallocate` tries
  2 MiB folios under `within_size` but never compacts (`defrag=madvise`), and host RAM here is too
  fragmented for them (`thp_file_fallback` 996 of 1024 for 2 GiB). A `MADV_HUGEPAGE` populate,
  which compacts, got 30 of 1024 and cut the pre-fault from 11.9 to 0.5-0.7 GiB/s, so it is not
  used. Read huge pages from `/proc/vmstat` or smaps (`ShmemPmdMapped`): this container's
  `/proc/meminfo` is LXCFS's and shows `ShmemHugePages` 0 always. Per-chunk files rather than one file with extents: a worker
  can touch
  only the chunks it was given, freeing a chunk is closing it, and a 12 GiB save is 48 descriptors,
  under `SCM_RIGHTS`'s 253 a message.
- **A save is a list of chunks.** At exit the worker writes `ASK <bytes>` on the control socket;
  the manager answers `ALIVE <n> <chunk_bytes>` and n chunks (all or nothing, within
  `hot-cache-cap-mib` less the other models' caches), or n = 0. When the free chunks are short the
  pool grows for the save at once, within `hot-cache-pool-max-mib` and MemAvailable -
  `mem-host-reserve-mib` - `hot-cache-pool-shrink-below-mib`, with chunks not pre-faulted (the
  save writes them); before 2026-11-16 a save took only what was free, and a 3.86 GiB save went to
  /dev/shm with 2 of 20 GiB free and the pool allowed 48. The worker lays one logical save
  file across them in order (offset L is chunk L / size at L % size), zeroing the old header first
  since chunks are reused, header last. n = 0, or no answer within a second (a crashed or dying
  manager), sends the save to the directories.
- **Handoff.** After the exit the manager reads the header from the first chunk; a complete save
  keeps the chunks it fills as the model's adoption, the unused ones and the previous save's go
  back to the pool. The next start inherits the list from descriptor 10 on
  (`--mem-kv-adopt-chunks n`) and adopts it as before (a loaded record punched out of its chunk).
  Before exec, descriptor sources are staged above the highest destination and then moved into
  place; temporary descriptors are closed. A fixed high staging floor is unsafe: starting at FD
  1000 under a soft `RLIMIT_NOFILE` of 1024 left room for only 24 inherited descriptors and
  prevented a 35-chunk Swift cache from starting (fixed 2026-11-16).
- **Fill, grow, shrink** (one background thread, every `hot-cache-pool-check-ms`): fill to
  `hot-cache-pool-initial-mib` (20 GiB) at start without blocking it; grow by
  `hot-cache-pool-grow-step-mib` when free pre-faulted space falls below
  `hot-cache-pool-grow-watermark-mib`, never past `hot-cache-pool-max-mib` nor past MemAvailable -
  `mem-host-reserve-mib` - `hot-cache-pool-shrink-below-mib` - `hot-cache-pool-grow-room-mib`, and
  not within `hot-cache-pool-regrow-hold-s` of pressure having taken something back (without that
  margin and hold the pool grew to the brim, the next small host claim took a worker's layer copies
  back, and the pool grew again: 40 growths and 11 take-backs in 50 minutes on 16 Nov); when MemAvailable -
  `mem-host-reserve-mib` falls below `hot-cache-pool-shrink-below-mib`, drop free chunks, the
  longest unused first, below the initial size too (logged). Returned chunks are faulted again in the
  background (their holder punched holes).
- **The general allocator.** Owners are names, not models, and chunks know nothing of KV: phase 3
  puts the engines' host store (parked KV, snapshots) on the same chunks (§12).
- `/manager/status` reports the pool (chunks, free faulted/unfaulted, held by owner, grown, shrunk,
  faulted bytes and seconds, refused asks) and each model's cache (chunks, entries, size).
- **Live** (2026-11-15, Swift): the 10 GiB pool pre-faulted in 1.76 s (5.7 GiB/s) in the background
  at start. One 2.68 GiB save (3233 entries, 7 snapshots, nothing copied from VRAM): 1613 ms into a
  fresh memfd (1.66 GiB/s, protocol 1) against 878 ms into 11 pre-faulted chunks (3.05 GiB/s);
  adopted from the chunks in 3.0 ms, the restored turn byte-identical to the control. What is left of
  the save's time is the engine's per-entry checksum and copy out of pinned host slots.
- The pool's options are read at start (a manager restart applies them; a reload does not).

### 7.2 RAM copies of parked layers (protocol 3)

A parked layer used to be decommitted and read back from its `.rlc` at ~3.3-4.5 GiB/s (Swift's
15.8 GiB in 2.8-3.6 s). Host RAM is the faster tier: measured on this card, D2H ~50 GiB/s, H2D
40.6 GiB/s from registered pages against 9.5 GiB/s pageable, and registering pre-faulted pool
pages costs only 0.04 s/GiB (fresh ones 0.25-2 s/GiB).

- **The copy.** With `mem-weights-ram = on` the weights executor (core/mempress/x_weights.*) keeps a
  RAM copy of each parked group in chunks from the manager's pool: at a park, before the first unmap,
  it copies the group to host (D2H, from VRAM that is being freed anyway); at the restore, after the
  commit, it copies it back (H2D) instead of reading the file. A copy stays good after the restore
  (weights do not change), so the next park of that group is a bare decommit.
- **Layout.** The copies are an image of the parkable tail, deepest group at offset 0: parks take the
  deepest first, so a pool short of room still holds the groups that park first; groups without a
  copy restore from the file in the same restore.
- **Room.** At a park the engine asks the manager on the control socket (`ASK <id> layers <bytes>`)
  through its link thread (core/mempress/mlink.*); the manager gives what the pool has now, partial
  answers allowed, and grows for the rest (the next park asks again). Each chunk is pinned once with
  `rad_dev_map_file` (the engine's own userptr pin, so its copies take the DMA path) and kept while
  the worker lives; the worker never pins more than it was given.
- A layer or host-store request that cannot get enough free chunks posts its shortfall to the
  pool's maintenance thread. If growth cannot cover it, the manager asks peers to release
  reclaimable RAM using the existing acknowledgement rules. The original request can still
  receive a partial answer. Freed capacity is available to subsequent requests.

- **Prepared weights and disk limits (2026-11-16).** Production sets `layout-cache = off`:
  prepared base model layouts are not saved for future startups. (LoRA combinations had a separate
  15 GiB `cache/lora` of delta weights until 2026-11-18; delta weights and that cache were removed,
  12.2 GiB deleted, and adapters are now read from disk on every stack switch.)
- **Integrity.** A fully covered group without an original-file restore path may park only after
  a successful RAM copy or a sealed disk fallback. A refusal retains its VRAM. Restore checks
  retain the only backing on failure; they never substitute an unavailable container source.
- **Last-resort disk.** `mem-weights-spill-max-gib = 15` GiB is a separate shared disk budget in
  `mem-spill-dir/weights`. Copies are allocated only when RAM is unavailable or the manager reclaims
  the sole parked RAM copy. They are deleted after successful restore; they are not startup caches.
  Live copies are protected by file locks, orphaned copies are cleaned on allocation, and the disk
  free-space reserve still applies. Disabling or exhausting the budget refuses the move safely.
- **Pinned host allocations (protocol 19).** Workers reserve bytes with `HOST_CLAIM`. The manager
  subtracts the host reserve and unsettled grants before answering. Small allocations share a
  reservation. `HOST_DONE` settles it after allocation or abandonment, and a disconnected worker
  returns its outstanding reservations. On a pressure refusal the worker retries twice with backoff.
  The manager records a rolling minute of host and cgroup measurements at its pressure polling
  interval and emits the recent samples to its log on an OOM kill or unsuccessful worker exit.
- **Reclaim (rung H0).** The manager sends `RECLAIM <id> layers`. Before unmapping any sole parked
  RAM copy, the executor seals disk backups for all such groups. If any backup fails, it rolls back
  the new backups and retains every RAM chunk. The manager releases its chunks only after a
  positive `RECLAIMED <id> <bytes>` acknowledgement; refusal or timeout retains ownership. The
  configurable `mem-layer-reclaim-timeout-ms` defaults to 30000 for disk fallback IO.
  Order under pressure, and
  for an engine's host claim (`HOST_CLAIM`), only as much as is short: free chunks first (below the
  initial size too: free chunks are room kept ahead, never worth an engine or a worker's copies;
  krea2 was OOM-killed twice beside 14 GiB of them in a Swift/kroma/krea2 alternation with all
  three resident), then layer copies for what is still short, the set that fits best (the
  smallest that covers the rest alone, else the largest and again: a worker's set goes whole, so
  the choice of worker is what keeps a 0.06 GiB claim from costing Swift its 16 GiB, as it did on
  16 Nov with free chunks standing by), then (MemAvailable under `mem-host-reserve-mib`, which the
  hypervisor can bring about at any time) the saved KV of stopped models, oldest first, and last
  (rung H4, still under the reserve with nothing of the pool left) the least recently used idle
  worker, stopped cleanly with its save, one a check. A worker's layer chunks return to the pool at
  its exit.
- **Sizing.** `hot-cache-pool-initial-mib` 20 GiB, `hot-cache-pool-max-mib` 48 GiB (12 GiB of saved
  KV plus Swift 15.8, kroma 7.1, krea2 7.0 and qwen 3.7 GiB of layers), always within MemAvailable -
  `mem-host-reserve-mib` - `hot-cache-pool-shrink-below-mib`.

## 8. Reload and rolling restart

- **Reload** (`SIGHUP`, `systemctl reload radiance-manager`, or `POST /manager/reload`): the
  manager re-reads radiance.conf, the routes file (with the LoRA profiles it expands) and the key
  file. Routing changes (routes, keys, listing, limits) apply at once. For each worker it compares a fingerprint of the
  worker's *resolved* options (every row of the engine's own `--print-config`, minus the port and
  the descriptors) with the running worker's. Only workers whose options changed restart, and
  only when idle (nothing in flight or held); until then they keep serving with the old options
  and `/manager/status` shows `restart pending`. A model whose section was removed is stopped when
  idle; a new one is served on demand. A configuration that does not parse is refused whole and
  the running one stays.
- **Rolling restart for a new build** (`POST /manager/restart`, or `?model=NAME`): workers are
  restarted one at a time, each when idle: SIGTERM (it saves its KV into the hot cache), wait for
  the exit, start it again only if it was running (so a restart never loads a model that was not
  resident), wait until ready, then the next. Requests that arrive meanwhile are held (section 5).
  Rebuilding `build/` and calling this is how an engine change reaches production without
  restarting the manager.
- Restarting the manager itself is only for a change to the manager's own code or listen address.

## 9. Manager restart semantics

- **Stop** (`systemctl stop/restart radiance-manager`, SIGTERM/SIGINT): the manager stops
  accepting, sends SIGTERM to every worker and waits (`worker-stop-timeout-s`); each saves its KV
  into its hot cache. Then, with `persist-on-shutdown`, each complete hot cache is written to
  `mem-kv-save-dir` as an ordinary `.rkv` file (chunked, punching the memfd behind the copy so RAM
  is not doubled); the next manager's workers adopt it from the directory. Workers die with the
  manager: acceptable, and the KV survives.
- **Crash** of the manager: every worker gets SIGTERM from PDEATHSIG, gets no answer on the
  control socket (section 7, step 5), and saves to `mem-kv-save-dir` through the existing path;
  SIGPIPE is ignored, so the dead pipe does not kill it first. systemd restarts the manager
  (`Restart=on-failure`); the next workers adopt the files.
- The unit uses `KillMode=mixed` (SIGTERM to the manager only, so it orders the shutdown; SIGKILL
  to whatever is left at `TimeoutStopSec`).

## 10. Observability

- `GET /manager/status`: per worker its state, pid, port, uptime, requests in flight and held,
  limit, starts, last exit (code or signal, and when), last start failure, `restart pending`, the
  fingerprint, and its hot cache (resident bytes, the last complete save's entries, snapshots,
  size and age); plus totals (hot-cache bytes against the cap, connections).
- `GET /metrics` (the key, like every route): the manager's own state in Prometheus text
  (`manager/src/metrics.rs`). The pool (`radiance_manager_pool_chunks{state}`, `_pool_bytes`,
  `_pool_held_chunks{owner}`, `_pool_grown_chunks_total`, `_pool_shrunk_chunks_total`,
  `_pool_refused_total`, `radiance_manager_hot_cache_bytes`), the VRAM ledger
  (`radiance_manager_vram_ledger_bytes{state}`), the claims and orders
  (`radiance_manager_claims_total{result}`, `_claims_committing`, `_claims_arbitrating`,
  `radiance_manager_orders_total{kind,result}`, `radiance_manager_park_freed_bytes_total`), each
  worker (`radiance_manager_worker_state{model,state}`, `_worker_starts_total`, `_worker_in_flight`,
  `_worker_held`, `_worker_yielding`, `_worker_resident_bytes{model,class}`,
  `_worker_extents_age_seconds`, `_worker_pool_chunks{model,purpose}`), and the card as the manager
  measures it against its thresholds (`rad_mem_pressure_level{tier="vram",device}`,
  `rad_mem_tier_free_bytes`, `rad_mem_tier_headroom_bytes`). The engines' own `/metrics` are at
  `/upstream/NAME/metrics`. Test: manager e2e `manager_metrics_move_with_their_events` (each series
  read before and after its event).
- `GET /running`: llama-swap's shape, for existing scripts.
- Logs: `journalctl -u radiance-manager` (every line prefixed `[model]`), and over HTTP
  `GET /logs?model=&lines=` and `GET /logs/stream[/upstream|/{id}]` (a live text stream, replacing
  `/logs/stream/upstream`).
- The manager logs each start (`starting`, `ready in 18.2 s`), stop, exit (`exited 0 after 4.9 s`),
  hot-cache handoff (`hot cache: 9 conversations, 8.2 GiB handed to the next start`), reload
  decision, and every 503/429 it issues itself.

## 11. The unit; llama-swap retired

- `deploy/manager/radiance-manager.service.in` (filled in by the build with this checkout's paths, installed by
  `ninja -C build install-service`): `ExecStart=/opt/radiance/build/bin/radiance-manager`,
  `WorkingDirectory=/opt/radiance`, `Environment=RADIANCE_HOME=/opt/radiance/build/radiance_home`,
  the ROCm PATH, `KillMode=mixed`, `TimeoutStopSec=120`, `Restart=on-failure`,
  `ExecReload=/bin/kill -HUP $MAINPID`, `Conflicts=` the standalone Swift units.
- The cut-over from llama-swap was made on 2026-11-15 (deploy/manager/README.md, "Live cut-over
  record"). On 2026-11-16 llama-swap was removed: `deploy/llama-swap/`, its installed unit and
  drop-ins, `runtime/llama-swap/`, its scripts, the cut-over and rollback scripts. There is no
  rollback router; its tests are `manager/tests/router_ported.rs`.

## 12. Phase 3: the manager as the single memory authority

Today each engine runs an agent on the shared board (`/dev/shm/radiance-mem`, MEMORY_PRESSURE.md
§5): an engine that needs memory claims it from the others (free chunks, then parks, then telling
the least recently used idle engine to exit), and every engine reads every other's reports. With a
manager that already knows every worker's state, its requests in flight and held, and its start
cost, the decision belongs in one place. Not built now: v1 changes the router without changing
arbitration, one moving part at a time.

**The global extent table.** The manager keeps a table mirroring every worker's `mp::Table`. A
unit stays at the granularity the engines already use (a layer group, a conversation's KV, a pool's
free chunks, an arena), never a tensor. Each unit records:

| Field | What |
| --- | --- |
| id | stable: (worker instance, the worker's extent id); a restarted worker's units are new ids |
| owner | the worker and model |
| class | slack, kv_idle, cond, weights, working (`mp::Class`) |
| weights | the layer index and its park-group order; groups park deepest first and only as a contiguous tail (a group parks only when every deeper group is parked, restores in the reverse order) |
| KV | the conversation's chain root and its block ranges (depth), with the partial-park unit |
| bytes | VRAM and host bytes |
| state, tier | resident, parking, parked (host / spill), restoring, dropped; VRAM, pinned host, the hot cache, disk |
| pins / in use | a pinned unit is working and never a candidate |
| last_use | the worker's clock, rebased to the manager's at the event |
| clean/dirty, restore source | whether a durable source exists (container, layout cache, rebuild) or the host copy is the only one (host store, spill file) |
| park and restore cost | the worker's estimates from calibration (µs), updated from measured moves |
| generation | the worker's `gen`, bumped on every state change |

**Priority is computed, not stored.** The manager computes each candidate's order with the policy
as a pure function of the table, the budgets and the time (the existing `mp::policy` rules: the
ladder by class, the score idle / (restore + park + ε), the anti-thrash hold, the weights'
deepest-first tail), ported to Rust and checked against the C++ rules by shared test vectors
(the same scenario files, both sides asserting the same plan). Nothing in the table is a priority.

**Workers stay the only writers of their own extents (I8).** A worker pushes every change as an
event (`add`, `state` with the new generation, `touch`, `pin`/`unpin`, `remove`, `totals`) over one
persistent connection to the manager, never polled: the control socket, one end of a unix
`socketpair` every worker already inherits in v1 as descriptor 5 (`RAD_MANAGER_FD_CONTROL`, unused
by v1 workers), which can also carry descriptors (`SCM_RIGHTS`). The manager plans and sends orders (`park`, `restore`,
`decommit slack`, `exit`) naming the unit and the generation its plan saw; the worker executes on its
loop thread and acknowledges with the new generation, or refuses a stale generation, in which case
the manager re-plans from the newer events (MEMORY_PRESSURE.md §11 "Stale plan").

**Budgets and allocators.**

- **The manager owns the physical VRAM blocks.** The feasibility probe passed
  ([VMEM_SHARING_PROBE.md](VMEM_SHARING_PROBE.md): import, map and kernel writes in a worker; data
  intact across a worker's exit and SIGKILL; two workers sharing one handle; the manager at 0 VRAM
  and 6 MiB RSS). The manager, in native Rust, creates physical blocks with
  `hsa_amd_vmem_handle_create`, exports each with `hsa_amd_vmem_export_shareable_handle` as a
  dma-buf fd, and passes the fds to workers over the control socket (`SCM_RIGHTS`). Workers (C++)
  import (`hsa_amd_vmem_import_shareable_handle`), reserve VA, map, set access and compute on them
  as on their own. A block held by the manager outlives a worker's exit, so weights and KV survive
  a restart in VRAM, and workers of the same weights map one shared copy.
  - **The flush rule** (mandatory while the kernel's unmap defect stands, MEMORY_PRESSURE.md
    Stage 5). A worker that unmaps any handle, shared or its own, runs the 2 MiB flush
    (`flush_by_map`: a 2 MiB `pool_allocate`, `allow_access`, `pool_free`) **in its own process**,
    after the unmaps, before it reuses that VA and before it reports the handle dropped. The stale
    translation lives in the unmapping process's GPU VM: a flush in the manager does nothing for
    the worker (probe 4e aliases), and holding the pages in the manager does not make an unmap safe
    (4f: a worker that reuses the VA overwrites the old, still shared, pages 100% of the time). The
    manager frees or re-lends pages only after the worker's report, or after the worker has exited
    (an exit was not seen to leave stale translations, 2a/2b).
  - **Release is refcounted.** Releasing a handle in the manager frees nothing while any worker
    maps it (4a/4b). So reclaim is: the manager asks; the worker unmaps and flushes; the worker
    reports with the new generation; the manager releases, and the pages go back to the card when
    the last reference does.
  - **Handle sizes.** Weights go in a few large handles (import + map 0.05-0.3 ms/GiB at 64 MiB-1 GiB
    per handle); 2 MiB handles only for elastic KV, where the granularity is the point (7-27 ms/GiB,
    most of it a step in `import` past ~32 handles a batch).
  - **Accounting from the manager's own handle ledger.** sysfs `mem_info_vram_used` counts shared
    memory once; fdinfo counts it in full in every holder (the manager and each mapper, marked
    `drm-shared-vram`), so the board's fdinfo attribution would count it N+1 times. A worker's
    private part is its fdinfo minus `drm-shared-vram`. The engine needs a separate counter for
    imported bytes (`rad_dev_vmem_imported`, beside `rad_dev_vmem_committed`), or its
    ledger-against-fdinfo check is off by every imported byte.
  - **Mechanics.** At most 253 fds per `SCM_RIGHTS` message (`SCM_MAX_FD`), so large hand-offs are
    batched. Exports are CLOEXEC, so a worker gets an fd only through the socket; the manager may
    export a fresh fd per hand-off and close it after (the handle needs no long-lived fd, 2c). All
    HSA calls run on one dedicated thread in the manager (`handle_create` can block), with
    `hsa_init` (45-53 ms) at startup; the manager creates no queue and runs no kernel, so its
    context costs 0 VRAM.
  - The Rust side reuses `tools/vmem-share-probe/`: bindgen bindings to
    `/opt/rocm/core-10.0/include/hsa` (`hsa.h`, `hsa_ext_amd.h`) and safe wrappers whose ownership
    encodes the order: `Runtime` (hsa_init/shut_down) → `Gpu` (agent and pool lookup) →
    `VmemHandle` (released on drop; borrows the runtime, so it cannot outlive it) → an export fd
    (`OwnedFd`, CLOEXEC). To add: a handle carries the set of workers that map it and cannot be
    dropped while that set is non-empty, only after each mapper's unmap-and-flush report.
  - One shared test runs both sides, the Rust manager and the C++ worker
    (`tools/vmem_share_probe.hip`), through create → export → import/map → write → unmap → flush →
    report → release → reuse by a third process, and fails on any word of the third process's
    memory that the worker's stale mapping reached (the probe's 4c/4d cases as a regression test).
  - **Fallback** (a driver or card where sharing fails): VRAM stays a budget the manager grants per
    worker. Each worker allocates its own; the manager grants a ceiling, and a worker that needs more
    asks, and the manager orders parks or an exit elsewhere and raises the grant by what was freed
    (from the card's free memory, as the arbiter does now). A worker never commits past its grant.
- **Host RAM for the hot cache is a real allocator in the manager.** The memfds of section 7 become
  the parking tier: a worker's host-store segments are slices of manager-owned memfds, mapped and
  registered by the worker, so a park lands in manager RAM, survives the worker, and a stop only
  writes back resident entries and the index. The manager allocates and frees those slices against
  `mem-host-reserve-mib` and `hot-cache-cap-mib`, so host RAM has one accountant.

**What replaces the board.** The `/dev/shm/radiance-mem` board is removed: its reports become the
event stream, its claims become requests to the manager, its exit orders become the manager's
orders (or a SIGTERM from the manager itself), and `mem-exit-wait-ms`, the arbitration rounds, the
watermarks and the slack settings move to `[manager]`. `scripts/radiance-capacity.py` reads
`/manager/memory` instead.

**A worker that loses the manager** (the control socket closes, or no answer within a deadline) keeps the
grant it has and parks nothing on anyone's behalf: it serves what fits in its current budget, its
own allocations fail over budget as they would on a full card (requests wait or get 429/503 by the
existing admission rules), and it gives nothing away until a manager is back. A hand-started engine
with no manager runs with a budget of the card's free memory at its start, as a single engine does
today without the board.

**Order of work.** (1) The event stream and the mirrored table, read-only beside the board, with
the manager's plan compared against the board's decisions in the log. (2) Orders from the manager,
the board's arbiter off. (3) Host-store segments in manager memfds. (4) Remove the board.

**Built (3c): the manager arbitrates, per worker, the board kept as the rollback.** A worker with
`mem-arbiter = manager` (protocol 5) sends its VRAM claim on the control socket,
`CLAIM <id> <bytes> <why>`, instead of posting it to the board, and waits for
`GRANT <id> <bytes> <rounds> <exits> <freed> <why>` or `REFUSE <id> <shortfall> <why>`; it sends
`DONE <id>` once the memory is committed. The manager (`manager/src/arbiter.rs`) runs the board
arbiter's loop from its own table of pushed extents (`EVENT extents`, which now carries the
engine's epoch): one claim at a time; the need net of the card's free memory (sysfs, capped by what the compute driver will still give, AMDKFD_IOC_AVAILABLE_MEMORY; the claimer's
`--mem-device`), the reserve and the claims granted and not committed; the ladder with the slack as
hysteresis only (`policy.rs`, held to the C++ by the vectors); park orders in parallel and exits one
by one, with the bodies a board arbiter sends to `/admin/mem/park` and `/admin/mem/exit` on the
workers' loopback ports, stamped with each engine's epoch; the credit wait for the card to show the
memory free and the commit settle; and an engine whose park gave back less than an eighth of its plan
left out of later rounds in three steps (slack, then idle KV, then everything).
The tunables are `[manager]` keys (§14: `mem-arbitration-rounds`, `mem-park-deadline-ms`,
`mem-credit-wait-*`, `mem-exit-wait-ms`, the watermark and slack settings); none is read from a
worker's options. An engine started by hand has no manager and claims from nobody. A managed
worker whose control link is dead is held to what it had committed when the link died; if the
manager does not answer within the claim timeout plus 5 s, the claim is refused.
**The extent table is a mirror of whole pushes, and the arbiter plans from fresh reports (E56,
decided 2026-11-16).** The design had the workers push each extent change as an event and the
manager plan from its table. As built, and kept: a worker pushes its whole table as one
`EVENT extents` when it changed since the last push (at most every `--mem-publish-ms`, and a
keep-alive after 5 s), the manager replaces its copy of that worker with it (never merges), and
the arbiter, at plan time, reads each other worker's own report (`GET /admin/mem`), for which the
engine accounts afresh on its loop. Per-extent events would not make the manager's copy any
fresher, because the engine's own table is not event-driven either: it is rebuilt by an
accounting pass on the engine's loop (`Engine::mem_account`, every `--mem-account-ms`, and at once
for a report), not written at each park, restore or allocation. A plan from the mirror would be up
to a second old (layers shown resident that a request has just pinned, a conversation shown idle
that is running); the report at plan time is what makes the plan exact, and its epoch is what a
park order is checked against. Making it event-driven means moving the engine's accounting from a
pass to the transitions themselves (every executor writing the table as it acts), which is the
phase 3f boundary: the manager performs the transfers then and knows them without being told. Until
then the mirror feeds `/manager/status`, `/metrics` (`radiance_manager_worker_resident_bytes`,
`_worker_extents_age_seconds`) and the claimer's own view; the orders' effect is read from the
card. Tests of exactly these semantics: manager e2e
`the_extent_table_mirrors_whole_events_and_the_arbiter_plans_from_fresh_reports` (events that say
4 then 6 GiB against a report of 20: the status shows 6, and an 8 GiB claim is served by a park
only the report can cover) and `mempress_agent_test`
`the_extents_event_is_the_whole_table_pushed_when_it_changed`.

`/manager/status` counts claims granted and refused, and how many are committing, and shows a
yielding worker.

*Yields (§3.5).* The manager counts an engine active by the requests it has admitted to it and not
seen finish, held ones included (exact and immediate, where the engine's report lags). A plan that
comes up short is planned again as if the other engines were idle; the active engines that plan
needs, once the claim has waited on them for the claimer's `mem-yield-after-ms`, yield: the manager
holds their new requests (as during a start; `/manager/status` shows `yielding`) while the running
ones finish, and the next plan parks or stops them. A yield ends when the claim is granted or
refused, or, as on the board, when the engine drained while requests arrived (a stop would lose
them): those go through and the claim stops waiting on that engine. A claim whose blocking engines
all wait on claims of their own steps aside (releases the arbiter for 200 ms) so theirs can go
first. The board still carries the reports the board arbiters read, so both kinds of engine share
the card during the change.

*Planning from fresh reports, and what counts against a claim.* The arbiter reads each other ready
worker's own report (`GET /admin/mem`) when it plans, as a board arbiter does: the extents its
executors can give back, committed as at least its resident VRAM, active while loading, exiting or
not answering, and active by the larger of the manager's admitted requests and the engine's own count
(an engine counts itself active for `mem-activate-hold-ms` after a request). A pushed view could be one
sent mid-render, with layers pinned. A grant counts against later claims until the card's free memory
has dropped by its bytes (10 s at most), the claimer's own grants included but for its startup claim
(its KV-carve claim counts that); a runtime claim's DONE comes before its commit. A 409 to an exit
order (active) waits for a fresh report rather than counting as nothing to give. Since 15 Nov every
model runs `mem-arbiter = manager` ([global]); with image engines parking instead of exiting (Stage 6c
in MEMORY_PRESSURE.md), host RAM per resident engine became the limit (§7.2's shrink order and rung
H4).

**Built (3d): the host store on the pool** (protocol 6, `mem-host-store-pool`, on for Swift). The
HostStore's pin backend is `core/mempress/storepool.*`: a segment (parked KV, snapshots) is a slice
of a pool chunk, asked for one chunk at a time (`ASK <id> store <bytes>`), mapped and registered by
`rad_dev_map_file`, so pinning costs what a pre-faulted memfd does and host RAM has one accountant.
A chunk wholly free goes back at once: `GIVE store 1` with its descriptor attached (SCM_RIGHTS); the
manager finds it among the worker's store chunks by inode and releases it. Under host pressure,
after layer copies, the manager sends `RECLAIM <id> store`: the worker trims its idle segments
(`HostStore::trim_idle`), their chunks come back as GIVE lines, then `RECLAIMED`. A segment larger
than a chunk, or one the pool has no room for, is pinned the ordinary way under the host-room rule.
A worker's store chunks return to the pool at its exit. Identity: a Swift conversation's turn 2
after every idle entry was parked to the pool-backed store matches the resident run. Not yet: a save
at stop still copies these entries instead of naming where they sit in the pool (the "survives the
worker" half of this design).

**Built (3e): the weights pool on VRAM blocks the manager owns** (protocol 9; gated: `vram-blocks`
in `[manager]` and `mem-vram-blocks` per model, both off by default).

- **The cut is the worker's.** A worker cuts its weights pool into blocks at its park groups' ends:
  one block a layer group, one for each run between groups (Swift: about a hundred blocks). It asks
  `ASK <id> vram/<key>/<first>/<n1,n2,...> <granule>` (the sizes in granules, at most 250 blocks a
  message and 500 a key; past 500 neighbours are joined and park only together).
- **The manager** (`manager/src/vram.rs`) loads HSA with dlopen at the first ask, runs every call
  on one thread, and keeps a ledger keyed `<worker>|<fingerprint of its options and binary>|<the
  worker's layout key>` (the worker's key names the file, the pool, the granule and the cut). A
  block is a `hsa_amd_vmem_handle_create` handle of the asked size, exported fresh for each
  hand-off (`hsa_amd_vmem_export_shareable_handle`) and passed by `SCM_RIGHTS`.
- **The worker maps each block whole** (`DeviceBackend::vmem_import`, `VMem::import`). A key that
  already holds the layout comes back marked filled, and `load_weights` writes nothing into the
  pool's device range.
- **Three facts of ROCr 1.21 on this card set that shape** (`tools/hsa-ipc-probe/`):
  1. *A descriptor a handle.* ROCr keeps a dup of the dma-buf for every imported handle until its
     release; a release while mapped does not close it. The first cut (protocol 7, one handle a
     2 MiB granule) needed 512 descriptors a GiB and failed at 2 GiB against the workers' open-file
     limit of 1024: `hsa_amd_vmem_import_shareable_handle` returned `OUT_OF_RESOURCES`, whose only
     source in the import is the failed `dup()` (`fdtest.cpp`).
  2. *A handle maps only whole.* `hsa_amd_vmem_map` takes an offset into the handle, returns
     success, and ignores it: every piece maps the handle's first bytes (`offs.cpp`: four pieces
     written 10/11/12/13 read back 13/00/00/00). Protocol 8 mapped a large block a granule at a
     time and loaded garbage weights on its first live trial (16 Nov, qwen-image, two minutes of
     failed renders). So a block is the unit of mapping and of parking, and the cut follows the
     park groups.
  3. *No pointer query on imported memory.* `hsa_amd_pointer_info` on an address mapped from an
     imported handle crashes inside ROCr. The backend answers address queries for a reservation
     that holds imported blocks from its own record (`aql.cpp locate()`).
- **Unmaps.** The unmap hook is set before the first import. `VMem::decommit` unmaps an imported
  block only when the range covers all of it (a range over part of one leaves it backed, as it
  leaves a granule with a byte outside the range). After the batch's flush the worker reports the
  blocks (`UNMAPPED <key> a-b,...`), the manager releases them and the driver frees the pages. A
  restore asks for the group's blocks again before its commit (`XWeights::set_backer`: fresh
  blocks, imported at the same addresses and written by the restore), and after a restore that
  brought the last parked block back and passed its check the worker sends `FILLED` again, so the
  key is whole and the next start maps it. A refused ask leaves the restore on the worker's own
  memory and the key partial (the next start then loads from the files).
- **A start on filled blocks parks like any other.** The load skips the weights' bytes but still
  notes every staged weight's layout-cache entry for the weights executor (without that, only
  0.79 of Swift's 15.8 GiB could park after such a start). A load that is writing a layout cache
  reads the weights once more: the cache is built from the bytes it rearranges.
- **A failed import** (a batch not given, a map refused) is undone through the same path: unmapped,
  flushed, reported, and the pool is committed as before. `mem-vram-blocks` needs
  `mem-vram-decommit = on`.
- **A restart** finds the key idle (the worker's exit clears its mappings in the ledger; the
  blocks stay). Its startup claim is counted net of its own idle blocks, which are on the card
  already, and the grant reserves them: no other claim releases them between the grant and the
  import. A claim of anyone else releases idle blocks first, least recently used first, before any
  engine is asked to park. A worker's blocks under other options or another build are released
  when it claims or asks, and all of them when `vram-blocks` is turned off.
- **A worker crash** leaves its blocks whole and idle: `filled` only if it had finished its load
  (`FILLED`), so a crash mid-load is loaded again from the files. **A manager stop or crash** ends
  every worker (§9), so the blocks go with the processes; the next manager starts with an empty
  ledger and the first start loads from the files.
- **Accounting.** The card counts a block once (sysfs); the ledger's held and idle bytes are in
  `/manager/status` (`vram_blocks`). In the worker an imported block is a committed extent like
  any other, so its report and its startup accounting are unchanged. Its `/admin/mem` accounting
  counts a block once, through the worker that maps it: the manager's fdinfo client (the worker's
  parent) is the same memory and is not summed among the other holders, the worker's imported
  bytes are reported (`accounting.imported`, `rad_dev_vmem_imported`,
  `rad_mem_imported_vram_bytes`), and what the manager holds that no worker's shared memory can
  cover is shown as its idle blocks (`owner_idle`). Before 16 Nov every client was summed, which
  put the manager's copy of Swift's weights under "others": `unaccounted` read about -15 GiB on
  every worker and `clients_resident` 45-49 GiB on a 32 GiB card.
- **Tests.** `cargo test vram` (the ledger against a fake HSA: restarts, batches, unmaps,
  reservations, stale keys); `mempress_weights_test_card`
  `imported_blocks_map_whole_park_whole_and_their_owner_keeps_every_byte` (every granule written
  with its own bytes and read back through a second mapping of the owner's blocks; the probe's
  case 4f on the engine's path: a restore's writes at the same addresses never reach the owner's
  block).
- **Live** (2026-11-16, qwen-image's file as an unlisted worker of its own with
  `mem-vram-blocks = on`, Swift resident beside it): the 3.76 GiB pool is 34 blocks; a fresh start
  imports them in 59 ms, loads and is ready in 2.5 s; a forced restart
  (`POST /manager/stop`, then a render) maps them again in 0.7-1.7 ms (median 0.9), reads 0 bytes
  of the container and is ready in 0.5 s (min 0.5, median 0.5, max 0.8 over 103 starts). 100
  forced restarts, a 768x768 render after each: 100 of 100 identical to the reference
  (`b60752df7b06d61e`), the ledger at 3.76 GiB throughout; Swift's deterministic answer unchanged
  before and after.
- **Live on Swift** (2026-11-16, `mem-vram-blocks = on` in `[model:radiance-swift]`, `vram-blocks =
  on`): the 15.80 GiB pool is 97 blocks, mapped again in 2-3 ms. A forced restart is ready in
  1.5 s (median of 116 starts) against 10.6-12.6 s for a load from the files, and answers its
  first request 2.38 s after the stop (median of 100; min 2.37, max 2.64) against 11-14 s. 100
  forced restarts, the deterministic answer after each: 100 of 100 identical
  (`a3e484936d53d8e1`); 30 more back to back, identical. Parks while on blocks: ten
  park-and-restore cycles of 0.5 to 15.8 GiB (blocks unmapped, released, taken again, `FILLED`),
  identical each time, and the restarts after them map filled blocks. Decode unchanged
  (108 tok/s). The first restart after a worker held 16 GiB of pinned RAM copies was once seen to
  take about 8 s before its first line (the old process's teardown; not 3e's).
- **Not yet:** only the weights pool, one rank; `filled` is trusted without a check of the bytes
  (the card-side sums could ride on `FILLED`); a key with some blocks parked at the worker's exit is
  loaded whole at the next start (the manager could say which blocks are filled); two workers of
  the same weights do not share a key (the key carries the worker's name).

### 12.1 Phase 3f (design, after 3e): the manager performs the transfers

Ruled 2026-11-16. Once the manager owns both ends of a park, the VRAM blocks (3e) and the RAM pool
chunks (§7.1), it also runs the copy between them. The engine hands over *what* (ranges); the
manager does the transfer, tunes it, and measures its speed, so calibration has one owner that sees
every transfer on the card. Not built; nothing below is measured yet unless it says so.

**Roles.**

| Step | Engine | Manager |
| --- | --- | --- |
| Park | quiesces the ranges (no kernel of its own reads or writes them after its barrier), names them, waits | copies VRAM to pool chunks, times it, answers done |
| | verifies if it wants (its card-side sums, taken before the barrier, against the manager's sum of the host copy), then unmaps, flushes, reports `UNMAPPED` | releases the blocks that are wholly unmapped |
| Restore | asks (a claim), maps the blocks it is given, waits | makes or keeps the blocks, copies pool chunks to VRAM, times it, answers done |
| | verifies (card-side sums), resumes | keeps or frees the host copy (clean weights: kept; KV: the engine says) |

**What a range is.** The engine never passes addresses, only positions in memory the manager owns:

- weights: a park group is a contiguous run of a key's blocks, `(key, offset, length)`;
- KV and snapshots: a list of `(key, offset, length)` the engine supplies, one conversation's
  blocks scattered through its KV pool. This needs the KV pool and the arena on manager blocks
  too, which 3e does not do (weights only). The runtime maps a handle only whole and keeps a
  descriptor a handle (§12, Built 3e), so an elastic KV pool on blocks needs a cut of its own:
  blocks of the KV chunk size, bounded by the open-file limit, which then has to be raised;
- the destination is the manager's choice: `(chunk, offset)` in the pool. The engine learns only a
  token for each parked range, to name it at the restore or to drop it.

**The manager's side of the copy.** The manager maps a block into its own address space
(`hsa_amd_vmem_address_reserve`, `map`, `set_access`: its own handle, no import), registers pool
chunks for DMA, and copies with ROCr's copy call (`hsa_amd_memory_async_copy`), which runs on SDMA
and needs no queue and no kernel of the caller.

**Cross-process ordering: a transfer is an awaitable, ordered on the GPU side.** Two rules:

1. *The engine's barrier before the manager reads.* Nothing of the engine's reads or writes the
   ranges after its barrier, and the manager's copy does not start before it.
2. *The manager's completion before the engine's next pass.* The engine does not unmap (park) or
   read (restore) before the manager's copy, and its check, are complete.

Both are carried by **HSA IPC signals**, not by lines on the socket, so the hot path has no CPU
round trip:

- Each worker shares two signals with the manager for a transfer, `barrier` and `done`, created
  with `HSA_AMD_SIGNAL_IPC`, exported with `hsa_amd_ipc_signal_create` and attached in the other
  process with `hsa_amd_ipc_signal_attach` (the 32-byte handles go over the control socket once,
  when the transfer channel is set up).
- The engine's compute queue completes onto `barrier` after the last kernel that touches the
  ranges. The manager submits its copy with `barrier` as a dependency
  (`hsa_amd_memory_async_copy` takes dependency signals; a barrier-AND packet does the same on a
  queue) and with `done` as its completion signal.
- The engine's next pass waits on `done` with a barrier-AND packet at the head of its own queue, so
  its kernels are held by the card, not by a thread.
- The socket carries only the description: `PARK <generation> <ranges>` (sent before or while the
  last kernels run) and the result (`PARKED <token> <sum> <ns>`). The generation is the extent's
  (§12): an order for an older generation is refused.
- **In the manager** each signal is a Rust future: the HSA thread registers an async handler
  (`hsa_amd_signal_async_handler`) that completes a tokio oneshot, so a park or a restore is
  `let moved = transfer(ranges).await`, and its duration is the calibration sample.
- **In the engine** the completion queues a continuation on the loop's job queue (the bookkeeping:
  extent state, generation, the `UNMAPPED` report after its unmap and flush). The kernels
  themselves need no continuation: the barrier packet orders them.

*Measured* (2026-11-16, `tools/hsa-ipc-probe/ipcsig.cpp`: two processes with their own `hsa_init`,
plain HSA, live engines on the card; 2000 rounds each, 200 for the packet):

| Path | median | p90 | max |
| --- | --- | --- | --- |
| IPC signal released in one process, waiter in the other (either direction) | 0.2 µs | 0.3 µs | 44 µs |
| a byte on the unix socket, reader blocked in `read()` | 4.2 µs | 4.8 µs | 94 µs |
| release in one process to the completion of a barrier-AND packet on the *other* process's queue (the GPU-side wait) | 15.6 µs | 16.1 µs | 27 µs |

- IPC signals work across processes on this card and ROCm build: create, attach, wait and release
  in both directions, every status checked.
- A barrier-AND packet on an attached signal holds the queue until the other process releases it:
  never early in 200 rounds (2 ms watched each), always completed after the release.
- A copy submitted in one process with the other's `barrier` as its dependency did not complete in
  0.5 s while the barrier was held, and after the release its completion reached the first process
  through `done` 97 µs later (a 2 MiB copy included).
- The 0.2 µs is a waiter that is still spinning: ROCr's blocked wait spins before it sleeps, and
  the probe released within 0.3 ms. A waiter that has gone to sleep was not measured; expect the
  cost of a kernel wake-up, as for the socket.
- So against a socket acknowledgement the signals save about 4 µs a hop, which is nothing beside a
  copy. Their value is the ordering itself: the card holds the engine's next kernels and the
  manager's copy, with no thread in either process between them.
- **A queue is not free.** The manager's context went from 0 to 140 MiB of VRAM (fdinfo) when it
  created a queue. A manager that only copies with `hsa_amd_memory_async_copy` and waits with
  signals needs no queue of its own; whether the first copy alone costs VRAM is still to measure
  (the probe had made its queue first).

A manager that dies mid-copy takes its workers with it (PDEATHSIG), so no engine acts on a
half-written range. A worker that dies mid-park leaves a host copy the manager drops and blocks
that are still whole; its `barrier` never fires, and the manager's future ends when the worker's
exit is seen, never by a timeout guess.

**The flush rule applies to the manager too.** The stale translation lives in the unmapping
process, and with 3f the manager is one: after it unmaps a block from its own address space it runs
the 2 MiB flush itself, before it releases the block or maps anything at that address. To keep
that rare, the manager keeps a block mapped for as long as it holds it (address space is free), and
unmaps in batches only when blocks are released.

**To find out before building (a probe, as for 3e: `tools/vmem-share-probe` grown by these cases).**

| Question | Why it decides the design |
| --- | --- |
| The manager's cost once it copies: VRAM and RSS after its first `async_copy`, with no queue of its own | Today it is 0 VRAM and 6 MiB. A queue costs 140 MiB (measured); ROCr may create one internally, or a blit object, on the first copy |
| Copy rate from the manager, VRAM to registered pool chunks and back, one copy at a time | The engine's own SDMA queue copies Swift's 15.8 GiB of layers back in 399 ms, 39.6 GiB/s, the link's rate (16 Nov, once engines had a DMA queue again); the manager must match it |
| Whether a second stream helps at all, and SDMA queues as a resource | Measured in the engine (16 Nov): SDMA alone is the fastest copy-back; adding a blit kernel on a second stream slows it (80% SDMA 442 ms, an even split 612 ms, against 399 ms). The "two streams, 34 GiB/s" figure came from a time when no engine had a DMA queue and both halves were copy kernels. So the manager needs no kernel and no second stream for speed: one SDMA queue. The card has 2 SDMA engines with 6 queues each (`num_sdma_engines`, `num_sdma_queues_per_engine` in the KFD topology), shared by every process; the earlier "no DMA queue of this process's own" was a path comparison in the engine, not a shortage. To measure: how many of the 12 ROCr takes per process, and a manager copy while two engines copy |
| Identity across processes: the engine writes, barrier, the manager reads; the manager writes, done, the engine reads | The two ordering rules above, checked word by word under load (the signals themselves are proven; the bytes are not yet) |
| A sleeping waiter's wake-up latency on an IPC signal, and `hsa_amd_signal_async_handler` on an attached signal | The manager's futures rest on the handler; the probe only waited synchronously |
| The 4c/4d aliasing cases with the manager as the process that unmaps | The flush rule for the manager's own unmaps |
| Registering pool chunks in the manager: cost per GiB, and whether the engine's own registration of the same chunk can go | Pinning was the expensive part in the engine (0.04 s/GiB pre-faulted, 0.25-2 s/GiB fresh) |

**What moves and what is deleted.** The copy paths of `x_weights` and `x_kv` (TierExec's copy to
and from host, the pinned windows, the RAM-copy streams), the host store's pinning, and the
engine's calibration of copies move to the manager; the engine keeps the barrier, the naming of
ranges, the unmap and flush, and the verification. `mem-calib` becomes the manager's file, written
from the transfers it performed. §14's table says so.

## 13. Changes elsewhere

- **AGENTS.md:** one engine binary plus one manager binary, both built from this tree by the same
  build, never frozen copies; "llama-swap launches radiance directly" becomes "the manager launches
  workers": `build/bin/radiance-manager` starts every engine as a child process with the command
  line it owns, under the contract in `core/manager_protocol.h`; there is no wrapper between them; model options are in `[model:NAME]`, routing in
  `[manager]`/`[manager:NAME]`.
- **radiance.conf:** a `[manager]` section, one `[manager:NAME]` per model that needs routing
  keys, and the router-owned engine flags moved into `[model:NAME]` (image models' whole command
  lines become sections; they need an `[image]` section).
- **Engine:** `--protocol-version` (core/main.cpp), `core/manager_protocol.h`, `--mem-kv-save-fd`, `--mem-kv-adopt-fd`, `--mem-kv-save-fd-cap-mib`
  (core/config.cpp), the fd modes of `SaveWriter` and `SavedFile` (core/mempress/kvsave.*), and
  their use in `XKv::save`/`adopt` (core/mempress/x_kvsave.cpp).
- **llama-swap**: removed on 2026-11-16 (§11).

## 14. The ownership boundary between the manager and the engine

Decided 2026-11-16. Every memory and lifecycle concern has exactly one owner. This section is the
rule for phase 3e, for the board's retirement, and for every later change: a change that gives a
concern a second owner is wrong, however convenient.

**The rule.**

- The **manager decides**. It owns every decision that involves more than one worker, every
  resource that is shared between workers or outlives one, and every worker's life cycle.
- The **engine executes and reports**. It owns the work on its own GPU memory (map, unmap, flush,
  copy, check), the content of its own caches, the scheduling of requests it has been given, and
  the truth about its own extents. It never decides for another engine, never reads another
  engine's state, and holds no policy about who gets memory.
- An engine may always **ask** (a claim, an ASK) and may always **give back**. Neither is a
  decision about anyone else.
- A **hand-started engine** (no control socket) is a single engine: its budget is the card's free
  memory at its start, it claims from nobody and parks for nobody. That is a mode of the executor,
  not a second arbiter.

**The table.** "Today" is the tree at b7af27a1; "deleted" is what leaves the engine in the board's
retirement (the exact list is confirmed file by file when it is done, and this table is updated in
the same commit).

| Concern | Owner | The engine keeps (executor only) | Today, and what is deleted from the engine |
| --- | --- | --- | --- |
| VRAM claims and arbitration: who gets memory, from whom, in what order | manager (`arbiter.rs`) | sends `CLAIM`, waits, commits, sends `DONE`; turns a `REFUSE` into the request's 503 | Live for every model since 15 Nov (`mem-arbiter = manager`). Deleted: the board arbiter (the claim rounds, credit waits and exit orders in `agent_board.cpp`), `mem-arbiter` itself, the fallback of a claim to the board |
| The ladder across workers: which worker gives memory, how much, in which rung order, the anti-thrash hold between workers | manager (`policy.rs`) | chooses *which of its own units* fill an order (see the content row): it is the expert on its caches | Both sides plan whole today (`core/mempress/policy.*` and `policy.rs`, held together by shared vectors). Deleted: the C++ planning over other engines' extents and the vectors' C++ half for it. The engine keeps only the choice inside its own budget |
| Thresholds: the VRAM reserve, watermarks, slack, rounds, deadlines, yield and exit waits | manager (`[manager]` keys, each with the drift test) | none of them | Engine options today (`mem-vram-reserve-mib`, `mem-watermark-*`, `mem-slack-*`, `mem-arbitration-rounds`, `mem-park-deadline-ms`, `mem-credit-wait-*`, `mem-exit-wait-ms`, `mem-yield-after-ms`, `mem-hold-*`, `mem-score-epsilon-ms`), read by the manager from the claimer's resolved options. They move to `[manager]`; the engine options are deleted |
| The extent table of one worker | engine (the only writer, I8) | builds it at each accounting pass, bumps generations, pushes it whole when it changed (`EVENT extents`), answers `/admin/mem` afresh | Unchanged |
| The global table: every worker's extents side by side | manager (a mirror, never edited) | - | Deleted: the board's reports, and every read of another engine's record |
| Park and restore as seen by the engine: quiesce, name the ranges, unmap and flush, map again, verify | engine | all of it | Today the engine also runs the copies (`x_kv`, `x_weights`, the arena and state parks). The orders come only from the manager (`/admin/mem/park`, `/admin/mem/exit` now; lines on the control socket later) |
| The transfer itself: the copy between VRAM and host RAM of a park and a restore, its tuning and its speed | manager, from phase 3f (it owns both ends: the VRAM blocks and the pool chunks) | hands over the ranges, waits for done, verifies | Engine today (the TierExec and weights copy paths, the pinned windows). They move to the manager in 3f and are deleted from the engine; until 3f the engine is the one owner |
| When to trim slack and when to restore in the background | manager (an order, or a grant of the engine's claim) | a restore it needs for a request it holds is a claim; giving free chunks back is always allowed | An engine timer today (`mem-slack-idle-ms`; `mem-unpark-quiet-ms` was never read by anything and is removed). They stay only as "give back" and "ask"; the pressure level they key on comes from the manager, not from the engine's own reading of the card |
| The unmap flush and the commit settle (the driver defects) | engine | runs the 2 MiB flush in its own process after every unmap batch, before it reuses the address or reports | Unchanged: it cannot be done from outside the process (probe 4e) |
| Card accounting: free VRAM, grants not yet committed, what each worker holds | manager (sysfs, its grant list, its block ledger) | reports its own committed and resident bytes; checks its own ledger against its own fdinfo | Deleted: the engine's attribution of other processes' VRAM, the start overhead learned on the board (`mem-overhead-weight`; the manager learns it per model) |
| Physical VRAM blocks (3e) | manager (`vram.rs`: create, export, the ledger, release) | imports, maps, unmaps and flushes, reports `FILLED` and `UNMAPPED`; never releases what it did not create | Built, gated off. Memory private to a worker (elastic KV, the arena) is still committed by the engine itself until it moves onto blocks; that is execution inside a grant, not ownership of the card |
| The host-RAM pool: chunks, growth, shrink, the order of reclaim under host pressure | manager (`pool.rs`) | maps and pins the chunks it was given; gives a free one back; obeys `RECLAIM` | Managed pins acquire a host reservation. The engine's host budget records the allocations by tag |
| Saved KV across a worker's exit (the hot cache) and its persistence at the manager's stop | manager (the chunks, the handoff, the cap, the persisted files) | writes and reads the save format; verifies lineage and checksums | The directory save stays only for a hand-started engine and a dead manager |
| RAM copies of parked layers | manager owns the memory; engine owns the copy's validity | copies, checks sums, drops a bad copy | Unchanged |
| The disk tier's budget (spill room) | manager | writes and reads its spill files | The engine reads `statvfs` itself today; moves with the host budget |
| Worker life cycle: start, stop, restart, reload, crash handling, exit orders, the least-recently-used stop under host pressure (rung H4), any future idle TTL of a whole worker | manager | exits when told and saves first | Deleted: engines ordering other engines to exit (the board's rung 4), an engine waiting for another to be gone |
| Admission ahead of a worker: holding during a start or a yield, the in-flight limit, the manager's 429 and 503 | manager | - | The limit's value is the engine's resolved `max-queued-requests + max-waiting-requests`: one number, in `[model:NAME]` |
| Scheduling inside a worker: its FIFO, sequence slots, batching, the interleave | engine | all of it; its own 429 is a backstop at the same number, never a second policy | Unchanged |
| Whether a worker is active (may be parked or stopped) | manager (the requests it admitted and has not seen finish) | reports loading and exiting | Deleted: `mem-activate-hold-ms` and the engine's own activity vote, once the manager's count is the only input |
| Content: which conversations a cache holds and for how long (`prefix-cache-ttl`), the context floor, and what to park first within the engine's own budget | engine (ruled 16 Nov: each engine is the expert on its own caches) | - | Unchanged: the manager owns bytes and the order between workers, never content |
| Calibration (transfer bandwidths, commit and park costs) | manager (ruled 16 Nov: it performs the transfers from 3f, so it measures them itself, stores the values and plans with them) | until 3f: measures its own copies and reports the numbers. After: only what it alone can time (its own map, unmap and flush) | The engine reads and writes `mem-calib` today; the file moves to the manager, and the engine's calibration of copies (`calib.*`) is deleted with its copy paths |
| The board (`/dev/shm/radiance-mem`) | nobody: removed | - | Deleted: `board.*`, the board half of `agent*.cpp`, `mem-state-dir`, `mem-board-*`, `mem-report-timeout-ms`; `scripts/radiance-capacity.py` reads the manager |
| The protocol between the two | `core/manager_protocol.h` (one file, mirrored and tested on both sides) | - | Unchanged |
| Routing, keys, presets, ports, logs, the options fingerprint | manager | - | Unchanged |

**How the retirement applies it.** One step at a time, each with a full build, the tests and a live
alternation run before the next:

1. A worker with a manager does not join the board; its claims, reports and exit orders use the
   control socket only. The board code still exists but no manager-run worker executes it.
2. The rollback (`mem-arbiter = board`) is removed only when step 1 has served every model through
   an alternation of all of them with no board directory present, and a hand-started engine has
   been shown to run alone as a single engine.
3. The dead code is deleted in the same change that removes the option, not left behind a switch:
   the board, the C++ arbiter, the C++ planner where nothing calls it, and the options above.
4. The thresholds move to `[manager]`.

Nothing is left with two owners between steps: during step 1 the board is the rollback of a whole
worker (one option), never a second arbiter of the same claim.

**Step 1 is built and live (2026-11-16).** An engine whose claims the manager decides
(`mem-arbiter = manager`, a control socket, one rank on `--mem-device`) does not join the board
(`Agent::arbitrated()`, `core/engine_mem.cpp`): its startup, carve, LoRA, restore and regrow claims,
its KV save and its runtime claims go by the manager; its extents are pushed as `EVENT extents`
from the same publish tick; park and exit orders arrive on its loopback port as before. Its log
says `claims arbitrated by radiance manager (no board)`. An engine the board would not have taken
(another card, several ranks) still claims from nobody. Live with every worker restarted on it:
8 Swift/kroma/krea2 alternations and a qwen-image render, every answer and image identical, 53
claims granted and none refused, the hot cache saved at each stop, and `board.json` listing no
engine and not written again. Rollback of a worker: `mem-arbiter = board`.

The start overhead the board used to learn per model is no longer learned; it had settled below
zero for every model (a start uses slightly less than its demand), so nothing was being added.

**Steps 2 to 4 and Stage 4b are built (2026-11-16).** The engine is an executor that reports; the
manager is the only arbiter and the only owner of a threshold.

*A hand-started engine runs alone (step 2).* The manager tells every worker it has one with a flag
of its own, `--manager-link` (protocol 10), the hot cache on or off; before, a worker used the
control socket only under `--mem-kv-hot-cache on`, so `hot-cache = off` (like `mem-manager = off`)
started workers that claimed from nobody. Without the flag an engine is a single engine: its budget
is the card's free memory as it finds it (it no longer counts what other engines hold as its own to
take back), every claim of its own is granted at once, a park or an exit order is refused
`409 no_manager`, and it reads no pressure level. Tests: `mempress_agent_test`
`a_hand_started_engine_runs_alone_it_parks_for_nobody_and_reads_no_pressure` and
`a_managed_engine_takes_orders_and_its_pressure_level_from_the_manager`; manager e2e
`every_worker_is_managed_arbitrated_and_told_the_pressure_with_the_hot_cache_off`.

*Deleted from the engine (step 3 and Stage 4b), file by file.*

| Gone | What it was |
| --- | --- |
| `core/mempress/board.h`, `board.cpp` | the `/dev/shm/radiance-mem` board: records, the claim queue, the lock |
| `core/mempress/policy.h`, `policy.cpp` | the C++ ladder (`plan_vram`), the host ladder (`plan_host`, called by nothing), pressure, slack, the score |
| `core/mempress/params.h`, `params.cpp` | the policy's tunables as engine options |
| `core/mempress/agent_board.cpp` (now `agent_orders.cpp`) | of it: joining and leaving, the arbitration rounds (`board_views`, `execute`, `wait_free`, `wait_gone`), yielding, the learned start overhead. Kept: claims to the manager (with the dead-link budget), the extents push, the orders an engine carries out |
| `core/mempress/agent.cpp`, `agent.h` | of them: the shadow plans (`shadow`, `run_shadow`, `drain_shadow`, `peer_views`), the engine's own pressure computation, the loopback transports to other engines (`fetch`, `post`), the board's claim list in the report |
| `core/mempress/mevents.*` `mev_plan`; the manager's `shadow()` and `EVENT plan` | the phase 3b comparison of the board's plan with the manager's |
| `core/mem/gpu_lease.h`, `gpu_lease.cpp` | the GpuLease (Stage 4b) |
| `Engine::memory_control`, `memory_control_now`, the reconcile thread, the initial runtime admission (`core/engine.cpp`) | the lease's control of an engine's KV cache. Kept: the sequence-limit resize rung 0a uses, as `Engine::mem_resize_sequences` |
| `/admin/memory`, the `memory` object of `/capacity` (`core/server`) | the lease's route |
| `Server::hold_admission` | the engine's own yield; holding is the manager's, ahead of the worker |
| the image-first virtual KV (`Pools::configure`'s `kv_virtual_mib`, `KVManager::carve`'s initial budget), `kvstream_prefix_host_off` | lease-only paths, and a switch that sized nothing |
| `tests/gpu_lease_test.cpp`, `mempress_board_test.cpp`, `mempress_policy_test.cpp`, `manager_policy_vectors_test.cpp` | their tests. Order handling moved to `mempress_agent_test.cpp`; the pressure boundaries to `manager/src/policy.rs`. `tests/data/policy/vram_vectors.json` (the retired C++ ladder's frozen plans) was removed on 2026-11-18, when the LoRA delta it ranked was retired |

Options removed, each refused by name with what replaced it (`g_removed` in `core/config.cpp`, one
`config_test` case an option): `--mem-arbiter`, `--mem-manager`, `--mem-state-dir`,
`--mem-overhead-weight`, `--mem-host-watermark-floor-mib`, `--mem-disk-watermark-floor-mib`,
`--gpu-policy`, `--gpu-peak-mib`, `--image-first-virtual-kv`, `--shared-gpu-device`,
`--shared-gpu-min-headroom-mib`, `--gpu-memory-mib`, `--vram-weights-mib`, `--vram-kv-mib`,
`--prefix-cache-mib`, `--prefix-cache-host-mib`, `--host-headroom-mib`,
`--image-min-available-ram-mib`. Renamed: `--gpu-headroom-mib` to `--vram-reserve-mib`,
`--mem-board-poll-ms` to `--mem-claim-retry-ms`, `--mem-board-update-ms` to `--mem-publish-ms`.

*The thresholds are `[manager]` keys (step 4).* `mem-vram-reserve-mib`, `mem-watermark-fraction`,
`mem-vram-watermark-floor-mib`, `mem-slack-fraction`, `mem-slack-cap-mib`, `mem-hold-min-ms`,
`mem-hold-restore-multiple`, `mem-score-epsilon-ms`, `mem-arbitration-rounds`,
`mem-park-deadline-ms`, `mem-credit-wait-multiple`, `mem-credit-wait-extra-ms`, `mem-exit-wait-ms`,
`mem-yield-after-ms`, `mem-free-poll-ms`, with the defaults the engine options had, and the
arbiter's own `mem-arbiter-poll-ms`, `mem-report-wait-ms`, `mem-grant-settle-ms` and
`mem-pressure-poll-ms`. The arbiter reads none of them from a worker's options. What an engine
still needs it is handed, never configured with:

| The engine needs | It gets it |
| --- | --- |
| the VRAM to leave unclaimed when it sizes itself | `--vram-reserve-mib N` on its command line, from `mem-vram-reserve-mib` |
| how long an ordered park may run | `deadline_ms` in the park order, from `mem-park-deadline-ms` |
| the card's pressure level (copy-on-idle, slack given back) | `PRESSURE vram none\|low\|high\|critical` on the control socket, at the handshake and on every change; the manager measures free VRAM against its reserve, its watermark and the grants not yet committed every `mem-pressure-poll-ms` |

Four engine options remain that sound alike and are the engine's own execution, not arbitration:
`--mem-claim-retry-ms` (when it asks a refused claim again), `--mem-reclaim-deadline-ms` (a park of
its own idle KV for its own use), `--mem-report-timeout-ms` (how long `/admin/mem` waits for its
loop), and `--mem-commit-settle-ms` (the driver's wipe after its own release).

*Live (2026-11-16 08:23 UTC, a087351a).* The whole-tree build, the serial fast tier (177 of 177
passed, 3 skipped for want of a card) and a restart of the manager with every worker on protocol
10. Swift's deterministic answer before and after (`a3e484936d53d8e1`), 8 Swift/kroma/krea2
alternations with the answer identical after each render, a qwen-image render (`b60752df7b06d61e`):
27 claims granted, none refused, the pressure line `vram none` sent to each worker at its start,
every worker started with `--manager-link --vram-reserve-mib 256`. The first Swift start refused
its previous save once ("another KV layout": the save identity had gained fields in 077a99c3).

*Live again (2026-11-16 12:56 UTC, 86480535)*, with the metrics, the claim that dies with its
claimer, the scenario and property tests, and the safety agent's batch (turn snapshots, the pool's
order of reclaim, accounting): whole-tree build, serial fast tier 178 of 178 (3 skipped for want of a
card), one manager restart. Swift `a3e484936d53d8e1` before and after, 8 alternations identical,
qwen-image `b60752df7b06d61e`; 27 claims granted and none refused, 52 park orders answered, and
`rad_mem_dropped_bytes_total` at zero for every reason on Swift.

Still in the engine and listed above as the manager's: the copies of a park and a restore and
their calibration (phase 3f), the host budget (`hostbudget.*`, until every pinned allocation asks
first), `mem-activate-hold-ms` (the engine's activity vote, beside the manager's count), and the
slack and unpark timers, which now key on the manager's pressure level.


### Claim progress and pre-admission safety (2026-11-16)

A pending HTTP request is not necessarily GPU work: LoRA admission may be waiting
for memory before submitting anything to the engine scheduler. The manager permits
parking that worker only when a current report says it is idle AND a memory claim
is pending. Missing reports, loading/exiting state, and nonzero engine activity
remain active. Any pending HTTP request independently prohibits a worker exit.
The exit protection is manager-local and is never part of the worker wire report.

When a claim cannot progress, a queued peer claim gets a turn even if its worker is
still starting and cannot report reclaimable extents. This prevents a LoRA claim
from blocking the KV carve that must complete another worker's startup. Neither
claim gets speculative memory credit: the manager still observes card free memory,
subtracts outstanding grants, and validates each executor response/epoch.

Before sending orders, validate_vram_plan rejects unknown extents, pinned/working/
absent memory, nonpositive or excess byte counts, active-worker/demander violations,
and exits that could discard pending requests. It checks actual memory classes
rather than trusting rung labels. A rejected plan produces a logged refusal and
no orders. Executors still revalidate orders against their current state.

The regression tests exercise both registry orders and three claim sizes, busy and
missing reports, stale epochs, successful orders freeing zero bytes, claimant
crashes and HTTP disconnects. Activity reconciliation checks all 54 combinations
of freshness, reported activity, pending requests and pending claims. The policy
suite checks 3,000 deterministic generated fleets, including exit protection;
corrupted-plan cases exercise the production validation gate directly.
Receipts for the failure, deliberate removal-of-fix checks, fixed suite and real
Swift-startup/Krea-LoRA overlaps are in docs/audits/evidence/2026-11-16/memory-refusal/.
