# Agent instructions for Radiance

## One engine, one binary, always the latest build

Radiance is a single inference engine with a single CLI. Text models and image
models are served by the same `radiance` executable.

- Every profile, script and service launches `build/bin/radiance` with
  `RADIANCE_HOME=build/radiance_home` (in profiles: `{root}/build/bin/radiance` and
  `{root}/build/radiance_home`). This is the output of `./build.sh` / `ninja -C build`.
- Do not create, package or point anything at frozen or per-model builds
  (`runtime/releases/...`, per-model `*-home` directories, or any second copy of the
  binary or its plugins). Do not add a profile that names a different executable for
  a different model or modality.
- llama-swap launches `radiance` directly: each model's `cmd` is the engine command
  line generated from its profile (`scripts/radiance_profiles.py`). There is no
  Python launcher layer; do not add a wrapper process between the router and the
  engine.
- llama-swap is unpatched upstream, the release pinned in `deploy/llama-swap/upstream.json`
  (`scripts/setup-llama-swap.py` installs it). Do not patch or fork it: the router routes,
  authenticates, starts engines and keeps logs; memory, queueing and admission belong to radiance
  (`deploy/llama-swap/README.md`, boundary section). A feature the router lacks goes to
  `deploy/llama-swap/upstream-proposals/` or into radiance.
- Engine options live in `radiance.conf` at the repository root (checked in): `[global]`,
  `[text]`/`[image]` and one `[model:NAME]` section a served model. Profiles pass only what the
  router owns (port, served name, the mode's concurrency and queue, GPU headroom, the lease); add
  a model's options to its section, not to its profile. `radiance --print-config` shows the
  resolved options and where each came from.
- Other configuration that a model needs at launch (adapter/aux JSON, policies) lives under
  `deploy/`, in version control, never inside a build output directory.
- A change to the engine reaches production by rebuilding `build/` and restarting the
  affected services, for all models at once.

Why: running text and image from different binaries, or from stale frozen copies,
lets the pieces drift apart and causes reliability and integration problems (for
example, a memory-control field one build understands and another rejects).

Consequence to keep in mind: `build/` is production. Do not leave it in a
half-built or failing state, and run the tests before restarting services.
