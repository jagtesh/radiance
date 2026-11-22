# Agent instructions for Radiance

## One engine binary, one manager binary, always the latest build

Radiance is a single inference engine with a single CLI. Text models and image
models are served by the same `radiance` executable. One supervising process,
`radiance-manager`, sits in front of them. Both binaries are built from this tree
by the same build.

- Production runs `build/bin/radiance-manager` (the unit
  `deploy/manager/radiance-manager.service.in`, installed by
  `ninja -C build install-service`), which starts every engine as
  `build/bin/radiance` with `RADIANCE_HOME=build/radiance_home`. Both are outputs of
  `./build.sh` / `ninja -C build`: the engine is C++ (CMake) and the manager is Rust
  (`manager/`, built by cargo with `--locked` from the same `ninja` run).
- Do not create, package or point anything at frozen or per-model builds
  (`runtime/releases/...`, per-model `*-home` directories, or any second copy of
  either binary or of the engine's plugins). Do not make anything start a different
  executable for a different model or modality.
- The manager launches workers: each engine is a child process of
  `radiance-manager`, started directly with the command line the manager owns (the
  served name, a loopback port, the hot cache's descriptors). There is no launcher
  script or Python layer; do not add a wrapper process between the manager and the
  engine.
- The two binaries agree through one versioned contract, `core/manager_protocol.h`
  (worker flags, inherited descriptors, the worker routes the manager calls, the
  hot cache's save header). The manager mirrors it in `manager/src/protocol.rs`; tests
  on both sides fail on a difference, and the manager refuses to start workers whose
  `radiance --protocol-version` differs from its own. Change the contract in both
  places and bump the version.
- The manager routes, authenticates, holds requests while a worker starts, starts
  and stops workers and keeps logs. It also owns the memory between the engines
  (`docs/MANAGER.md`, `docs/MEMORY_PRESSURE.md`): it arbitrates every engine's VRAM
  claim and sends park orders to the others (it is the only arbiter: there is no
  board, no GpuLease and no engine-side planner; the arbitration's thresholds are
  `mem-*` keys of `[manager]`, `docs/MANAGER.md` §14), tells each worker the card's
  pressure level, holds the
  host-RAM pool behind the hot cache, the parked-layer copies and the host store,
  owns Swift's weights' VRAM blocks (phase 3e, `vram-blocks`), and under host-RAM
  pressure takes copies back and, as a last resort, stops an idle model (rung H4).
  Queueing and admission inside a model stay with its engine; the manager's limit is
  the engine's own (`max-queued-requests + max-waiting-requests`).
- An engine is an executor that reports (`docs/MANAGER.md` §14): it asks the manager for
  VRAM, gives memory back and carries out the manager's park and exit orders, and decides
  nothing about another engine. Do not give the engine a policy threshold, a view of
  another engine or an arbitration path of its own. An engine started by hand (no
  `--manager-link`) runs alone as a single engine.
- All options live in `radiance.conf` at the repository root (checked in):
  `[global]`, `[text]`/`[image]` and one `[model:NAME]` section a served model, read by
  the engines; `[manager]` and `[manager:NAME]` (listing, capabilities), read
  by the manager. Every `[model:NAME]` section is a model the manager serves. Put a
  model's options in its section, never on a command line. `radiance --print-config`
  and `radiance-manager --print-config` show the resolved options and their sources;
  `radiance.defaults.conf` lists every option of both with its default
  (`scripts/gen-defaults-conf.py`).
- The only configuration files are at the repository root: `radiance.conf` and its siblings
  `lora.conf` (the image models' LoRAs and named stacks, in radiance.conf's format: `[MODEL]` its
  LoRAs, `[MODEL:PROFILE]` a stack; re-read when it changes) and `routes.toml` (the public IDs
  besides the models; TOML). Do not add a configuration file under `deploy/` or anywhere else:
  put the setting in a `radiance.conf` section, or add a sibling at the root. `deploy/` holds
  what installs or accompanies the service (the unit, chat templates, dashboards, the Mac's
  auxiliary services), `runtime/` the machine's state. API keys are in
  `runtime/manager/api-keys`, never in git.
- Build the whole tree, always: `flock /tmp/radiance-gpu-experiments.lock nice ninja -C build`,
  never one target (`ninja -C build radiance`, a plugin, the manager alone). A partial build
  leaves `build/` with pieces at different ABI or protocol versions, and the running
  workers load the plugins from `build/` at their next start (the ABI 37 -> 38 outage).
  Every relink of `build/bin/radiance` is seen by the running manager, so run the tests
  before it and do not relink while a change is half done.
- A change to the engine reaches production by rebuilding `build/` and a rolling
  restart (`curl -X POST localhost:8000/manager/restart`), which restarts the running
  workers one at a time, each saving its KV first. A radiance.conf edit reaches it by
  `systemctl reload radiance-manager`, which restarts only workers whose options
  changed. See `deploy/manager/README.md`.
- There is no second router. llama-swap was retired on 2026-11-16 (its tree, unit,
  scripts and rollback are gone; the router tests it had are `manager/tests/router_ported.rs`).
  Do not add another router, proxy or launcher in front of the engines.

Why: running text and image from different binaries, or from stale frozen copies,
lets the pieces drift apart and causes reliability and integration problems (for
example, a memory-control field one build understands and another rejects). The
manager is a second binary for one reason, the language it is written in; the
contract and the handshake are what keep the two from drifting.

Consequence to keep in mind: `build/` is production. Do not leave it in a
half-built or failing state, and run the tests before restarting services.
