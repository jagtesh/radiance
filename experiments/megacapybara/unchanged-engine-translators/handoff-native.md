# Native translator replica handoff

Current objective is to preserve the bounded correctness replica and migrate its
slow paths to efficient native R9700 execution. It is not a useful-performance
implementation yet. Original executable/checkpoint bytes remain intact; the
runtime and selected PTX bodies are explicitly adapted.

## Final control/cleanup state, 2026-10-31 05:05 UTC

The target-only same-Tiny greedy control completed in1600.01seconds:
`../results/20261031-unchanged-engine-target-greedy-v22/`. Its final receipt is
passed=true, returncode0, stop_reason=`API gates finished`, runtime801false,
final_runtime_failure_scanfalse, with unchanged original/isolated ELF hashes.
HELLO3, JSON12 and the2045prompt/64output greedy fixture finish normally.
Captured token-array hashes match the forest for all three phases; the canonical
parent-owned identity/text/cleanup comparison receipts are being finalized.

The control retained context4096, FP8 target activations, KV16/16 and the exact
forest target PTX/audit profile, with speculation explicitly disabled. A guarded
one-time EAX change shortened only synthetic warmup requests to624/824,
retaining byte-identical Engine/Settings snapshots at the mutation and the
normal final `Engine::forget` return. Settings and actual native KV capacity
remain4096. This is modified warmup execution, not observation-only or unchanged
native execution. API token capture was installed before requests with four
hardware breakpoint slots. `target-control-milestone.json` records strict final
evidence; `warmup-override.json` records the local control adaptation.

**No test process or GPU workload remains.** Former native935333, GDB935323 and
harness935012 are gone; their exact historic ancestry is in
`live-process-chain.json`. `cleanup-check.json` verifies GPU lock available and
localhost18948 reusable. Immediate post-exit bind initially encountered only
ownerless TCP TIME_WAIT, which expired normally. Tool session98251 is complete.
Do not act on stale PIDs without checking command identity.

The user redirected work to a fresh-agent handoff. No further GPU workload was
started afterward: shared launcher live smoke, less-instrumented timing and the
excluded matrix compiler diagnostic remain pending. Production services were
not changed. Future authorized work must retain serialized GPU ownership.

## Completed bounded evidence

The target-only path passes live checks. Linear DFlash2 v20 passes HELLO and
JSON42 with actual accepted drafts, context1024. Branching v21 passes HELLO,
JSON42 and both original held-out prompts at64-token output caps, context4096,
one conversation. Full captured token counts are3/12/64/64. The long outputs
are coherent reasoning at the cap, not completed coding/reasoning answers.
`forest-milestone.md` links the strict final receipt and original artifacts.

All23 captured forest commits validate their parent/path structure;15have
branching parents and6select noncontiguous paths. The first16-node alternate
commit is `[0,8,9,10,11]`. Greedy HTTP token stacks explicitly reach both
original `round_forest` and `round_tree`. Counts of mapped kernel names are
route evidence, not a percentage of the full engine port.

The forest profile has `--no-draft-tree-sampled`. The temperature1 HTTP fixture
is sampled HTTP with sampled-tree mode disabled; it does not prove sampled-tree
serving. The separate270seeded HIP selector cases are component evidence.
NVIDIA RNG/stream mapping parity, completed long tasks, concurrency and all
unselected kernels/modes remain unverified.

## Next safe commands

These are future commands; the control is already complete. CPU-only exact
comparisons use fresh output directories:

```sh
python3 experiments/megacapybara/compare_native_greedy.py \
 --left experiments/megacapybara/results/20261031-unchanged-engine-target-greedy-v22 \
 --right experiments/megacapybara/results/20261031-unchanged-engine-branch-tree-v21 \
 --phase code-greedy --out experiments/megacapybara/results/NEW-native-greedy-comparison
```

The same comparator supports phases `hello` and `json`. It checks model/engine,
request/context/target formats, final cleanup, complete accepted token counts,
ordinals and exact IDs. Use fresh output directories.

The foreground launcher/configurations are implemented, with native ELF/settings,
audit, runtime and PTX restore/hash checks, exact-child API socket ownership,
error watchdogs and final tail/error/hash checks. CPU guards15, complete CPU HTTP
clean/late-error lifecycle tests, four native restore/mismatch tests, and exact
forest argv/environment/payload identity against v21 pass. **Its own shared
live smoke has not run.**

```sh
# CPU-only complete artifact verification/restoration:
python3 experiments/megacapybara/unchanged-engine-translators/run_native.py --prepare-only
# Pending future GPU live smoke through the shared launch path:
python3 experiments/megacapybara/unchanged-engine-translators/run_native.py --smoke-test-and-exit
# Foreground default linear server until Ctrl-C:
python3 experiments/megacapybara/unchanged-engine-translators/run_native.py
# Explicit native branching profile; original long warmups:
python3 experiments/megacapybara/unchanged-engine-translators/run_native.py \
 --config experiments/megacapybara/unchanged-engine-translators/native-forest-config.json
```

Keep the GPU lock throughout an engine's lifetime. Native startup itself can
execute GPU work. Bound and clean whole process groups, bind localhost, preserve
4GiB host-memory headroom and never delete existing models to gain space.
`/tmp` is tmpfs: complete model files use18GB of host RAM and vanish on reboot.
All model/runtime hashes and immutable publisher URLs are in the configuration.
The47MiB native ELF/default settings have their own durable compressed snapshot;
a missing original restores into launcher state, while mismatches are preserved.
ROCm libraries remain `/opt/rocm/core-10.0/lib`.

## Why the current timings are slow

The quoted300prefill/83s and16decode/31s are actual target-only diagnostic
elapsed times. They are not useful performance. No per-operation timing or
counterfactual overhead fraction was captured; do not attribute them solely to
instrumentation. Scalar/shuffle matrix reconstructions, sequential/conservative
launch choices and diagnostic work all need measurement.

During those target-only warmups, no drafter/history FC/proposal/forest-commit
work or accepted-token GDB observer is active. The following work is active:

- Every mapped successful uncaptured launch queries real stream-capture status.
- Eligible small GEMV adds one stream synchronization, one blocking DtoH copy
  of `4*M*N`bytes, malloc/free and a full host finite scan, every launch.
- `add_norm_quant`: one sync and up to four blocking copies, `4c+c+c/32+4c`
  bytes, where `c=M*5120`. Last term is the optional residual.
- `silu_mul_quant`: one sync and up to three copies, `8c+c+c/32`bytes.
- Embedding: one sync and first-row `4*width`bytes readback.
- Verbose ZLUDA driver tracing and CPU hooks remain enabled. GDB observes
  prefill progress and runtime801; accepted-token observation starts after reset.
- Conservative `PREFILL_ROWS=1`, outer `PREFILL_CHUNK=16`, native NO_GRAPHS flag,
  and the software matrix payloads remain. The flag does not disable every
  drafter-internal graph capture/replay.

With forests, metadata inspection adds one sync plus six copies
`16+12*rows`bytes per multi verify, and one sync plus eight copies
`20+12*rows+4*keep`bytes per commit. Generic selector walk outside capture adds
one sync plus4/5copies (`952/980`bytes). Captured nodes are skipped; they are not
mistaken for executed kernels or synchronized while merely recorded.

Existing launcher switches `observer_enabled=false` and `trace_enabled=false`
remove diagnostic GPU sync/readback/finite scans and the trace library, without
changing arithmetic/PTX/identity/ABI/copy adapters. The launcher itself has no
GDB. CPU mapping/capture-status hooks remain. Such a less-instrumented timing
profile is **not yet live-validated**; it is a future bounded comparison, not an
established faster/correct winner. Removing LD_AUDIT entirely removes required
compatibility and is not that comparison.

Use the original/PTX/independent CPU correctness gates and exact request/token
parity when replacing slow arithmetic with native R9700/Radiance subsystems.
The FP16-MMA optimization prototype remains excluded: it fails function lookup
before any launch. Root's recovery/status documents cover its compiler evidence
and native kernel route inventory. Do not promote it based on primitive intent.
