# Proposal: config reload that keeps unchanged model processes running

Draft text for an upstream llama-swap issue/PR (mostlygeek/llama-swap). Not submitted; nothing
has been posted. Based on the patch this deployment carried from 2026-11-11 to 2026-11-15
(`radiance-discovery.patch` in git history: `reload.go`, `internal/router/reload.go`,
`internal/server/reload.go`, `reload_gate.go`, with tests), rebased mentally onto v273.

## Title

reload: keep processes whose model config is unchanged; drain instead of cutting requests

## Problem

On SIGHUP (or `-watch-config`) `llama-swap.go`'s `reload()` builds a new `Server`, swaps it in and
calls `old.Shutdown()`. Every process of the old server is stopped, including models whose
configuration did not change, and requests still running on the old server are cut off when their
process is stopped. For servers with long-lived in-process state (a KV/prefix cache, LoRA delta
weights, a model that takes minutes to load) a one-line change to another model's entry, an API
key, or a route costs every resident model its warm state and fails in-flight generations.

## Proposal

1. **Build first, then drain.** Construct and validate the candidate server as today. Then pause
   new HTTP admissions (answer `503` with `Retry-After: 1`) and wait a bounded time (10 s) for
   in-flight handlers to finish. Long-lived UI streams (`/api/events`, `/logs/stream*`) do not
   count and are closed by retirement so clients reconnect. If the drain does not finish, or the
   old scheduler still has queued requests, active swaps or a running startup preload, **defer**:
   log `reload deferred: ...`, shut the candidate down, resume admissions and keep the old
   configuration. Nothing is cancelled. The operator retries SIGHUP.
2. **Adopt unchanged processes.** With admissions paused and both routers idle, move each process
   whose complete effective `ModelConfig` is `reflect.DeepEqual` between old and new into the new
   router, together with its lifetime context, instead of stopping it. Each process gets its own
   `context.WithCancel` (today they share the router's `procCtx`), so retiring the old router does
   not cancel adopted processes; the old router's shutdown skips adopted IDs. Changed and removed
   processes stop as today; added and changed ones start on demand. A fresh scheduler inspects
   the real process states; no queue or in-flight counter is carried over.
3. **No implicit loads on reload.** The candidate is built without running `hooks.on_startup.preload`
   (reload is an administrative change, not a startup).
4. Log `reload: retained N unchanged workers` and `configuration reloaded`.

Routes, aliases, API keys and filters publish together when the new server is swapped in.
Routing policy changes (matrix sets, groups) apply to later admissions; adopting a process does
not evict a combination the new policy no longer allows.

## Semantics to document

- Worker identity is the router configuration only. Replacing a binary or a file a `cmd` refers to,
  without changing the model's config, does not restart its process; unload it explicitly.
- A reload with a changed `store.path` opens the new store first and closes the old one after the
  old handlers retire (as today).
- `-watch-config` uses the same path.

## Size and tests

About 250 lines without tests in the fork: a `reloadGate` (admission pause with a counter and a
drained channel), `router.AdoptUnchanged(next, previous)`, `router.ReloadIdle(r)` (asks the event
loop whether the scheduler has nothing queued, swapping or in flight), `Server.RetainWorkersFrom`,
a `preload` flag on server construction, and a FIFO `Idle()` method. Tests in the fork:
retained/changed/removed process lifetimes (`reload_test.go`), the gate's drain, busy-timeout and
UI-stream cases (`reload_gate_test.go`), and a production reload that kept an idle text model's
PID while a changed image model's process was replaced.

## Why it matters here

Radiance engines hold KV caches, parked KV on the host and LoRA delta weights (about 10 s to
rebuild); a cold Swift start is about 18 s. Until something like this is upstream, this
deployment treats `systemctl reload llama-swap` as a restart of every engine and applies
configuration only when the engines are idle (deploy/llama-swap/README.md).
