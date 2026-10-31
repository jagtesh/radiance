# Sustained Swift 27B + DFlash2 measurements

This directory contains a compiled C++ HTTP runner and isolated process launcher.
The launcher hashes the executable, model, plugins, profiles, prompts and runner;
the C++ process sends every inference request. Python only prepares the process,
records VRAM counters and summarizes saved receipts.

The six fixed task specifications are in `suite.json`: three coding and three
reasoning tasks. The runner renders medium-thinking prompts with the actual chat
template and calibrates repeated reference material to 1,792–2,048 tokens using
the model tokenizer. It saves the exact rendered prompts and hashes. This is a
synthetic fixed benchmark, not a claim of representative production traffic.

Each task runs greedy and temperature 1 / top-k 20 / top-p .95 with five seeds
and a 4,096-token cap. EOS remains enabled. Early stops are reported separately;
the summary never counts a short response as sustained throughput. Thinking
tokens remain in the native completion stream. Each receipt includes native
token IDs, text, stream arrival events, burst-aligned 512-token interval rates,
final server timings, before/after scheduler counters and VRAM snapshots. First
interval rates include prefill. The launcher additionally samples VRAM every
100 ms; this is periodic observation, not a proof about unobserved transient peaks.

The benchmark profiles reserve one critic slot and 6,272 MiB GPU headroom. The
extra 128 MiB covers measured kernel-loading overhead beyond the allocator's
6,144 MiB budget. The source deployment profile is untouched. The model remains
`models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad`.

## Build and run

From the repository root:

```sh
mkdir -p build/sustained-150
c++ -O2 -std=c++20 -pthread -Ivendor/cpp-httplib -Ivendor \
  experiments/megacapybara/sustained/runner.cpp vendor/cpp-httplib/httplib.cpp \
  -lcrypto -o build/sustained-150/runner-v2
python3 experiments/megacapybara/sustained/launch.py \
  --runner build/sustained-150/runner-v2 \
  --profile experiments/megacapybara/sustained/deployed.json \
  --out experiments/megacapybara/results/NEW_DEPLOYED_RUN
python3 experiments/megacapybara/sustained/summarize.py \
  experiments/megacapybara/results/NEW_DEPLOYED_RUN/measurements
```

GPU execution requires the host device namespace. In the managed sandbox,
`/dev/kfd` may be hidden even though the host has an R9700; use the authorized
host execution path. The launcher takes `/tmp/radiance-gpu-experiments.lock`
non-blockingly and refuses an occupied HTTP port. Do not overlap host builds,
GPU probes, diagnostic profiling or other inference with throughput measurement.
The launcher terminates only its own child server, on success or failure.

`experimental-linear.json` and `experimental-block.json` select the isolated
native build (`bash experiments/megacapybara/sustained/build-native.sh`). The latter requires a rebuilt ABI-matched `mcblock.so` in that
bundle's kernels directory. It replaces the draft selector as well as the block
verifier, so it is a combined experimental comparison, not isolated attribution
of a block-verifier speedup. Forest is not enabled: `--dflash-mode forest` is
explicitly refused until scheduler and selected-path state integration exists.
`--dflash-tree-nodes 16` is a configuration budget, not a claim that sixteen-row
execution has passed validation.

The native rebuild's FP32 drafter features fail deployed greedy parity on four
of six prompts. `build-selector-ablation.py` builds a separate architecture with
the deployed BF16 feature projection/storage, retaining the rebuilt ABI and
other code. Its `profile.json` restores parity on all six 4K-token prompts in
one repetition. `block-profile.json` selects the combined block plugin in that
same isolated home. These diagnostic profiles do not establish throughput or
sampled-distribution acceptance; their generated source and build command are
retained alongside the artifacts.

`experimental-block-diagnostic.json` enables per-op profiling and host stage
timers. Use it only with `diagnostic-suite.json` in a separate run; its throughput
is not comparable with the uninstrumented suite. `regression-8k.json` is the
separate longer-prompt screen. Neither has the five-repeat acceptance contract.

`compare.py BASELINE/measurements CANDIDATE/measurements --out comparison.json`
refuses different rendered prompt hashes, preserves missing/failed/early-stop
pairs and checks greedy token identity. It does not impose fixed-seed identity
on sampled outputs, nor promote a candidate based on raw TPS ratios alone.

`completed-answers.json` raises the cap to 16K for a separate one-repeat answer
screen. `quality_summary.py RUN_DIRECTORY` distinguishes natural completion,
capped output and missing final answers. It requires a separate assessment tied
to the exact output hash; reaching EOS never implies that an answer is correct.
Generated code is inspected before running its unmodified tests in a sandbox.
Compilation errors, test failures and timeouts remain in the receipts.

`dispatch_summary.py RUN_DIRECTORY` resolves the partial `RAD_R4D_TRACE` host
trace against the pinned library and saved process mappings. Direct HIP launches
are absent from this trace, including MXFP4 projections. For complete native
packet diagnostics, `build-route-diagnostic.sh` builds a separate executable with
native completion tracing enabled. This requires RelWithDebInfo because Release
deliberately excludes that instrumentation. It must not replace the executable
used for throughput qualification. `--wait` queues the diagnostic build behind
the shared experiment lock; without it, a busy lock fails immediately.

## Evidence and acceptance

`20261031-sustained-smoke-v1` is a 128-token harness check only.
`20261031-sustained-deployed-v1` was interrupted after host compilation overlapped
its early requests. Its samples are exploratory and excluded from acceptance.
Failures and partial samples are preserved rather than dropped.

The analyzer reports coding and reasoning separately for each sampling mode.
Round yield and time come from whole-request scheduler counter differences;
they can include prefill/tail effects and are not isolated GPU stage timings.
Passing the throughput gate requires all 15 sustained samples in each group and
a median of at least 150 tok/s. Overall acceptance remains false until a ten-minute
sequential soak, completed-answer checks, an 8K-prompt regression and the headroom
check also pass. A capped reasoning prefix is throughput evidence only.

Rollback is stopping the isolated launcher and using the original deployment
profile. No installed executable, model file or running production service is
replaced by this workflow.
