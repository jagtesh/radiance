# Agent instructions for Radiance

## One engine binary, one manager binary, always the latest build

Radiance is a single inference engine with a single CLI. Text models and image
models are served by the same `radiance` executable. One supervising process,
`radiance-manager`, sits in front of them. Both binaries are built from this tree
by the same build.

- Production runs `build/bin/radiance-manager` (the unit
  `deploy/manager/radiance-manager.service`), which starts every engine as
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
  and stops workers and keeps logs; memory, queueing and admission belong to the
  engines (`docs/MANAGER.md`, `docs/MEMORY_PRESSURE.md`). In this version the manager
  never stops one model to make room for another.
- All options live in `radiance.conf` at the repository root (checked in):
  `[global]`, `[text]`/`[image]` and one `[model:NAME]` section a served model, read by
  the engines; `[manager]` and `[manager:NAME]` (aliases, listing, capabilities), read
  by the manager. Every `[model:NAME]` section is a model the manager serves. Put a
  model's options in its section, never on a command line. `radiance --print-config`
  and `radiance-manager --print-config` show the resolved options and their sources;
  `radiance.defaults.conf` lists every option of both with its default
  (`scripts/gen-defaults-conf.py`).
- Other configuration that a model or the manager needs at launch (adapter/aux JSON,
  parameter sets in `deploy/manager/presets.json`, policies) lives under `deploy/`, in
  version control, never inside a build output directory. API keys are in
  `runtime/manager/api-keys`, never in git.
- A change to the engine reaches production by rebuilding `build/` and a rolling
  restart (`curl -X POST localhost:8000/manager/restart`), which restarts the running
  workers one at a time, each saving its KV first. A radiance.conf edit reaches it by
  `systemctl reload radiance-manager`, which restarts only workers whose options
  changed. See `deploy/manager/README.md`.
- llama-swap (`deploy/llama-swap/`) is the rollback, installed and disabled
  (`deploy/manager/rollback-to-llama-swap.sh`). Do not run both: they conflict on :8000.

Why: running text and image from different binaries, or from stale frozen copies,
lets the pieces drift apart and causes reliability and integration problems (for
example, a memory-control field one build understands and another rejects). The
manager is a second binary for one reason, the language it is written in; the
contract and the handshake are what keep the two from drifting.

Consequence to keep in mind: `build/` is production. Do not leave it in a
half-built or failing state, and run the tests before restarting services.
