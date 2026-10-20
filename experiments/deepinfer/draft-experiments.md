# DFlash2 execution experiments

All experimental flags default off. Keep the target model, drafter weights, sampling settings,
tokenized prompt, maximum output length, and concurrency fixed across an A/B comparison.
Root orchestrates GPU runs sequentially; these files do not start or stop services.

## Opportunity 1: pipeline stage measurement

Set `RADIANCE_EXP_DFLASH_PROFILE=1` on the server process. Capture its log while running a
fixed workload with a long prefill and at least 256 generated tokens. Each successful block
drafter step emits `EXPERIMENT dflash_stage` with context/query row counts, synchronized
context/query execution wall time, proposal readback wall time, and total driver time in ms.
Current logs carry `profile_version=2`: every pass drains all rank streams **before** starting
its timer and reports that drain separately as `upstream_wait_ms`. This can include queued target
prefill and already staged batch transfers. `driver_excluding_upstream_ms` subtracts those waits
from `total_ms`. Neither is a theoretical fully pipelined critical-path estimate.

**V1 logs without `profile_version=2` are superseded for stage attribution.** On context-only
prefill steps, `collect_step` can leave the target computation queued, and the old post-fence
charged that target work to `context_ms`. Preserve those logs for audit, but do not interpret
their context timing as drafter projection cost. The summary tool explicitly counts and excludes
V1 records; rerun diagnostics with a rebuilt V2 binary.

The context and query timings include sampler setup, worker barriers, issue and device execution.
The readback timing includes copying proposals and waiting for completion, after the query has
already been fenced. Total includes scheduler setup and both passes, but excludes publishing
proposals through `set_draft`. Context-only steps are reported separately by the summary tool.

```
python3 experiments/deepinfer/summarize-dflash-stages.py server.log > dflash-stages.json
```

These measurements identify the scale of auxiliary work and readback overhead. They are **not
a pipeline speedup**. Diagnostic fences intentionally perturb execution. Run the throughput
baseline separately with the flag unset. For existing engine phase measurements use debug
logging; do not use trace logging, which can dump buffers and synchronize execution.

No block-pipeline implementation is enabled: the target source taps and batch builder are reused,
context/query staging depends on host commit, and look-ahead currently advances serial-drafter
device state. Removing the block eligibility check would race those dependencies. A correct
implementation needs independently owned source taps, context/query batch lifetime management,
device-resident block proposal advancement, and cancellation/rollback tests before benchmarking.

### Target-integrated context prototype

`RADIANCE_EXP_DFLASH_CONTEXT_IN_TARGET=1` now implements a smaller, concrete execution-boundary
change borrowed from DeepInfer's `update_main_cache`: dense Qwen's ordinary target forward
issues DFlash2 context projection and KV stores after its final target logits operation. The
engine omits the separate context batch and worker barrier pair. The query still follows host
commit and proposal readback is unchanged; this is **not full block look-ahead**.

The prototype activates only for `--max-num-seqs 1` and TP1. Other scopes retain the ordinary
path and print a declaration note. It also falls back when context trimming, `RADIANCE_NO_DRAFT`
or `RADIANCE_DRAFT_NOCTX` is enabled. The capability is communicated by an additive builder
function; the existing `RadDrafterDecl` ABI layout is unchanged. Rebuild the core and plugin
together. Older plugins remain compatible with the new core because they never declare the
capability and its internal default is false.

Safety boundaries checked in source:

- Target batches already stage every KV group's slot mapping, including the draft group, and
  the normal target allocation covers all target rows. No source rows are compacted or copied.
- Context operations are declared after the target head. The builder extends logits liveness
  through the last declared operation; their bytes therefore cannot alias the later context
  scratch before sampling. A focused builder regression protects this invariant.
- Context writes include rejected verification suffixes. The following draft query overwrites
  these positions before reading them, preserving the existing block-driver invariant.
- Scheduler `block_begin`/`block_end` still run after commit, so only live committed sequences
  advance context watermarks. Cancellation does not introduce new host dereferences in the
  architecture path. No additional stream or outstanding look-ahead step is introduced.
- The optional aligned draft-snapshot hook runs after inline/separate context issuance and before
  the query, at the same engine boundary for both modes.

Benchmark baseline versus this flag at C1 with 11 GiB reserved (`--gpu-headroom-mib 11264`),
8K and 32K prompts and 512-token output. Record actual admitted context/KV capacity and memory
telemetry; do not assume that configuring a context limit means it fits the shared reserve.
Compare output/logit correctness, acceptance, TTFT, decode throughput, prompt/checkpoint
boundaries and cancellation. Use unprofiled runs to assess the execution change. With V2 stage
profiling, `context_in_target=1` means context cost is inside target collection/upstream timing;
the separate `context_ms=0` is **not** eliminated GPU computation. The existing V2 stage parser
must therefore not be used to estimate removed compute from inline-mode context fields.

## Opportunity 2: skip obsolete context passes

Set `RADIANCE_EXP_DFLASH_CONTEXT_TRIM=1`. The scheduler conservatively skips an entire
prefill context pass only when every live entry is outside its sequence's first query window.
It does not compact or renumber rows, so mixed batches retain the exact target-source mapping.
If any entry needs its context, the whole mirrored pass runs. The optimization retains extra
boundary rows instead of introducing a source-gather ABI; this is a safe first experiment,
not maximal per-row pruning.

Compare unprofiled baseline and trim with short prompts, prompts around 2,048 tokens, and
4,096/8,192-token prompts. Include two mixed-length requests under concurrency. Record TTFT,
prefill throughput, total latency, accepted tokens and output correctness. Then repeat a short
diagnostic run with both flags to verify fewer projected context rows for long prompts.
Boundary conditions must retain all rows needed by the first query; short prompts should
remain unaffected. Existing scheduler row-mirroring/cancellation tests must pass.

Save benchmark client output, effective service settings and logs beside each result. Report
trimming effects independently from prefill chunk-size or verification-prefix changes.
