# E3 first-rejection diagnostic: validation and reload gate

Prepared 2026-10-29. This is diagnostic instrumentation, not an enabled serving optimization. Keep `RADIANCE_DEBUG_DFLASH_FIRST_REJECTION` unset for normal serving. Environment presence enables it; setting it to `0` does not disable it.

## Completed preparation

The architecture snapshots coarse top-32 IDs before reranking and the reordered IDs afterward. The engine joins these snapshots to the next verification by sequence and exact proposal-prefix agreement. It reports only the first *reached* mismatch, after EOS truncation. Categories are target draw absent from coarse candidates (`coarse_miss`), present in coarse but absent from retained top-16 (`truncated`), or present in retained candidates but not chosen (`selector_miss`). Unmatched captures remain explicitly unclassified.

Independent review approved the source after fixing the I32 copy registration and asynchronous destination lifetimes. CPU helper tests pass. The model-free copy fixture and the log parser are compiled/prepared; their existence is not a claim of full-model runtime validation. Check current result receipts before assuming any GPU check has passed.

The isolated HIP build, model-free GPU copy test and four long full-model capture slices have passed; see the [preflight receipt](results/20261029-e3-preflight.md) and [full results](results/20261029-e3-report.md). The latter records partial diagnostic behavior validation, successful uninstrumented behavior checks and the non-winning unary ablation. Production was restored.

The diagnostic synchronizes readback and disables issue-ahead. Its TPS and round times are instrumentation-biased. Candidate membership does not establish conditional proposal probabilities, a rejection-sampling redesign, or continuation yield on a corrected tree branch.

## Build and small GPU gate

The isolated HIP build is `build/megacapybara-draft-diag`, targeting `gfx1201` with `/opt/rocm/core-10.0`. Required targets:

```sh
cmake --build build/megacapybara-draft-diag --target radiance qwen35_fp8 libr4d libref spechub libquant -j 4
```

After building, the lead alone runs the tiny copy test under the GPU lock and live-idle checks, into a new result directory:

```sh
python3 experiments/megacapybara/native_serial.py \
  --out experiments/megacapybara/results/e3-i32-copy-NEW \
  -- build/megacapybara-draft-diag/native_i32_copy \
  build/megacapybara-draft-diag/radiance_home/kernels/libr4d.so
```

This tests exact I32 copies with pitched source/destination, untouched source and sentinels, using 2,296 explicit device bytes. It does not require unloading the resident model. It does not test the complete graph, candidate capture or cross-step attribution.

## Full-model gate: coordinate before executing

A second complete Swift model does not fit beside the resident process. Unloading/restarting the current process discards its in-memory prefix cache (41,952 tokens before the first authorized window). Do not overwrite production plugins, change the router profile, or run historical scripts that assume the old service layout. The user authorized temporarily stopping llama-swap for this experiment batch. Do not infer indefinite future maintenance permission from this runbook.

If approved, first verify the resident is idle, the proposed port 18518 is free, all isolated artifacts exist, and recovery uses the unchanged critic-enabled router profile. Serialize the entire model lifecycle with `/tmp/radiance-gpu-experiments.lock`; the request runner also locks, so use one controlling lock owner rather than deadlocking on nested acquisitions. Other clients do not honor this advisory lock: a maintenance window must prevent traffic from loading the production model beside the diagnostic. If that cannot be ensured, stop and coordinate it rather than risking an out-of-memory collision.

The candidate must use its own executable and compatible plugin bundle. Runtime validation found that mixing with the old plugin home fails schema registration. Even the current AVX source omits `logit_softcap.mult` from its schema, so the successful isolated bundle explicitly excludes AVX rather than patching unrelated serving code. Use the single new home plus the GPU/reference filter:

```sh
RADIANCE_HOME=/opt/radiance/build/megacapybara-draft-diag/radiance_home \
RADIANCE_DEBUG_DFLASH_FIRST_REJECTION=1 \
LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib \
build/megacapybara-draft-diag/bin/radiance \
  --model /opt/radiance/models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad \
  --host 127.0.0.1 --port 18518 --tp 1 --served-model-name radiance-swift \
  --max-model-len 0 --gpu-headroom-mib 6144 --kv-cache-dtype fp8 \
  --max-num-seqs 1 --max-num-batched-tokens 2048 --max-n 1 --max-queued-requests 5 \
  --reasoning-effort medium --checkpoint-slots 8 --checkpoint-interval 2048 \
  --prefix-cache-ttl 0 --tool-strict-level function --critic-concurrency 1 --critic-queue-depth 8 \
  --kernels libr4d,spechub,libref
```

Capture stderr to a new restricted log: it contains token IDs and must use synthetic fixtures only. Verify mapped plugin paths and hashes, TP1, two physical slots (one reserved critic), seven drafts, and the snapshot copy ops in `/graph`. Do not accept a fallback to an old architecture/kernel as a valid test.

Use the existing runner against `--base http://127.0.0.1:18518 --contexts 2048 --kinds code,thinking --max-tokens 1024 --temperature 1.0`; its normal medium reasoning, top-k20, top-p0.95 and seed42 match E0. Save request boundaries around warmups separately or include them as a clearly identified separate interval. Parse each fixture's diagnostic log with:

```sh
python3 experiments/megacapybara/first_rejection_report.py SYNTHETIC_LOG
```

Require no malformed/impossible/duplicate records and zero unmatched captures before attributing the rejection gap. Compare coverage against the corresponding reached mismatch counters with EOS/all-accepted exclusions, not all rounds. Start with bounded code/thinking fixtures; add tool/stop/continuation checks before treating the instrumentation as generally validated.

On exit or failure, stop and reap only the process started for this diagnostic, then restore the unchanged router-managed Swift deployment and verify its executable/plugin identity, idle state and inference health. Report that the old in-memory cache was lost; do not describe a cold restored cache as preserved.

`diagnostic_window.py --allow-service-stop --mode diagnostic --port FREE_PORT --out NEW_DIRECTORY` implements the authorized lifecycle, lock ownership, synthetic fixtures and restoration guard. Modes `learned` and `unary` run without diagnostic readback; they explicitly clear inherited experiment flags and verify selector declarations. The script pins artifact hashes, so update/review the receipt if rebuilding. A cold graph's `issued` history is empty: compare static resolved declarations for restoration, and capture issued routes after actual requests separately. Post-response stop cancellation may need a short scheduler drain before idle checks pass.
