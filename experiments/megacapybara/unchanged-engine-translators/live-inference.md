# Genuine MegaCapybara weights: live ZLUDA attempt

Historical failure record: the later [target-only milestone](target-milestone.md)
passes exact HELLO and a completed arithmetic task through explicitly adapted
PTX/runtime support. The failed runs below remain excluded from performance
and quality claims. The later [linear DFlash2 milestone](dflash-milestone.md)
also passes bounded live HTTP checks. The current branching trial passes the
short checks and both capped long prompts; same-checkpoint greedy parity
and the shared launcher live smoke remain pending. The following sections preserve the earlier failures.

2026-10-31 follow-up to the [loader experiments](README.md). **A complete,
officially hash-verified tiny model loads into VRAM and the unchanged native
server starts on R9700. Live generation fails correctness.** Disabling native
CUDA graphs exposes missing-kernel errors that the graph-enabled run hides
behind apparently successful graph launches. There is no accepted inference
speed result or quality claim.

## Real model selection and capacity

Both official standard and uncensored repositories were inspected. `tiny` is
the smallest available full decoder container: 16594763776 bytes. Drafter,
MTP and vision files are auxiliary models, not smaller decoder alternatives.
The [saved repository metadata](../results/20261030-unchanged-engine-live-model-download/official-standard-metadata.json)
and [download manifest](../results/20261030-unchanged-engine-live-model-download/models.json)
pin the actual selection to repository revision
`2297f72ec151ea91be72468b0cfdf0f63a46fdcc`.

| File | Complete bytes | Verified SHA256 |
| --- | ---: | --- |
| [qwen3.8-27b-tiny.mcapy](https://huggingface.co/perkel/Qwen3.8-27B-MC/resolve/2297f72ec151ea91be72468b0cfdf0f63a46fdcc/qwen3.8-27b-tiny.mcapy) | 16594763776 | `5bec1521fd7f1c99a5150ae37dca06122fbf5745f1b7baa167cf20cfd7c41118` |
| [qwen3.8-27b-dflash2.mcapy](https://huggingface.co/perkel/Qwen3.8-27B-MC/resolve/2297f72ec151ea91be72468b0cfdf0f63a46fdcc/qwen3.8-27b-dflash2.mcapy) | 1293942784 | `e6cb73f63d7c85d8a3f8e15ff222b3d99b375c3437c2d61f031115fb04013854` |

The retained files are:

```text
/tmp/mc-unchanged-translators/models/qwen3.8-27b-tiny.mcapy
/tmp/mc-unchanged-translators/models/qwen3.8-27b-dflash2.mcapy
```

These are complete genuine payloads, not the earlier sparse metadata-only
input. Their full SHA256 values match the official LFS hashes. No existing
model was deleted. The decoder downloaded in 103.5 seconds and the drafter in
9.36 seconds; these are download timings only. The drafter was retained for
follow-up but not loaded: plain target decoding already failed correctness.

Before downloading, the GPU-visible host had 40 GiB RAM, about 32 GiB
available, 3.7 GiB free swap, 24 GiB free on `/tmp`, and 34.2 GB VRAM with
only 60 MB used. The sandbox's `/proc/meminfo` reported different limits;
the host-visible measurements governed the decision. See the
[capacity receipt](../results/20261030-unchanged-engine-live-model-download/capacity.json).
`/tmp` is tmpfs, so the retained model pair consumes approximately 16.66 GiB
of both tmpfs capacity and host memory. After downloading, about 16 GiB RAM
remained available and 6.5 GiB tmpfs remained free. The inference harness
monitored host memory every 0.5 seconds and would terminate the experiment
below 4 GiB available. That watchdog never fired; the live runs retained
roughly 12–13 GiB available at their lowest observed points.

## What actually executed

All runs used the original v1.38 ELF, byte-identical SHA256
`8711b19ae0dc136db545e577c045b3a908195c170b6f76c975d1417a18238843`,
copied to isolated `/tmp` run directories with the original settings file.
The identity-only `LD_AUDIT` shim remained explicit. It reports RTX5090,
SM12.0 and 170 multiprocessors to satisfy the native guard; it does not
replace kernels or convert a failed CUDA operation into success.

Common serving settings were native FP8 activations, KV6/6, no speculation,
8192 context tokens, one conversation, RAM/disk tiers zero, vision off,
no prompt reuse, localhost port18948 and 2 GiB VRAM reserve. **Neither
`--no-weights` nor `--no-verify` was passed.** The original loader printed
`790 blobs, weights in VRAM` and `checksums OK`, loading in approximately
3.0 seconds. This establishes genuine weight loading; it does not establish
successful target inference.

The first run issued a short greeting request and the exact long request
fixtures from `results/20261030-production/live-retry`:

| Fixture | Prompt tokens reported | Temperature | Top-k / top-p | Seed | Output limit |
| --- | ---: | ---: | --- | ---: | ---: |
| `code-greedy` | 2045 | 0 | 20 / 0.95 | 42 | 1024 |
| `thinking-sampled` | 2052 | 1 | 20 / 0.95 | 42 | 1024 |

System and user messages were preserved, with medium reasoning effort,
`cache_prompt=false`, and nonstreaming responses. Only the served model name
changed in the actual request. Original complete-request hashes are
`22d1cf6179a4b55898d93fd1c314b9e727b96cffe1d16869de2694893ece4253`
and `b7adfcb8b05ec517faa4ee7d21846f1765eeffbfba33a2ffb4ef1cfca8f8ec42`.
The reported prompt token counts match the historical Radiance fixtures.
Native responses and the copied historical results are preserved beside
each request in [the first live receipt directory](../results/20261030-unchanged-engine-live-v1/).

The model produced incoherent token strings, including for the greeting.
Its apparent roughly ten-thousand tokens/sec and implausibly short prefill
times are **rejected artifacts of failed execution**, not performance.
The receipt records API transport success separately from correctness
failure. The responses differ from historical Radiance, but the checkpoint
and quantization also differ, so equality was not a parity requirement and
there is no valid runtime comparison. No fresh Radiance control was run
after this failure.

## Traced graphs-on versus graphs-off

The official ZLUDA tracer was loaded from `trace/libcuda.so.1`, delegating to
the actual v7 `libcuda.so.1` through `ZLUDA_CUDA_LIB`. Merely setting
`ZLUDA_LOG_DIR` on the ordinary runtime does not enable this API tracer.
Both diagnostic runs used a short, <=16-token exact-HELLO instruction;
long fixtures are now skipped unless that basic instruction passes.

| Diagnostic | Real loading | HELLO result | Native error visibility |
| --- | --- | --- | --- |
| [Graphs enabled](../results/20261030-unchanged-engine-live-trace-graphs/receipt.json) | Checksums OK | 16 incoherent tokens, finish `length` | Graph launches and stream synchronization report success despite earlier missing work |
| [Native graphs disabled](../results/20261030-unchanged-engine-live-trace-no-graphs/receipt.json) | Checksums OK | Ends after one token, finish `error` | `GPU step failed: ring step: launch (no graphs): named symbol not found` |

The native graph switch is `MEGACAPYBARA_NO_GRAPHS=1`. Disassembly of
`megacapybara::graphs::launch` at `0x222020` shows the environment-presence
test and direct-callback path, followed by `cudaStreamSynchronize` and
`cudaGetLastError` checks. No engine patch was needed to select it.

The [graphs-on API summary](../results/20261030-unchanged-engine-live-trace-graphs/trace-errors.json)
and [graphs-off summary](../results/20261030-unchanged-engine-live-trace-no-graphs/trace-errors.json)
identify operational failures, including:

- `cuLaunchKernelEx` returns `CUDA_ERROR_NOT_SUPPORTED` for the
  `PROGRAMMATIC_STREAM_SERIALIZATION` launch attribute: 4396 calls with
  graphs enabled, 5170 with graphs disabled in these startup/check runs.
- `cuTensorMapEncodeTiled` returns `CUDA_ERROR_NOT_SUPPORTED`: 3648 calls
  in each diagnostic.
- `cuLibraryGetKernel` returns `CUDA_ERROR_NOT_FOUND` or
  `CUDA_ERROR_UNKNOWN` for required kernels, including `mx_gemm2_kernel`
  and `dn_seq_tc_kernel`: 23 not-found and 11 unknown errors in each run.
- Dumped PTX diagnostics include unsupported packed FP6 conversions and
  other instructions; the actual missing functions remain a separate
  kernel-translation requirement.

Not every startup probe returning an error is causal. The examples above
come from operations the running decoder tries to use. The traced
`cuStreamSynchronize` calls reported success; no asynchronous synchronization
failure was observed that explains away the missing launch/lookup work.
The evidence supports missing work being tolerated by the graph-enabled
path. It does not establish that every CUDA graph is universally broken,
or that overriding a launch attribute would resolve missing kernels/TMA.

Full API logs and per-module parser diagnostics are preserved as `.gz`
files in each diagnostic receipt directory, with file hashes in
`trace-module-manifest.json`. Original dumped PTX/CUBIN artifacts remain
under `/tmp/mc-unchanged-translators/runroots/<receipt-name>/zluda-log/megacapybara`.
The genuine model files remain available for a future translator or direct
AMD-kernel implementation. No wider format sweep or DFlash2 live claim is
made after plain decoding failed this basic gate.

## Reproduction

`live_probe.py` verifies the complete real decoder SHA256 before launch,
uses the shared GPU lock nonblocking, bounds startup/requests/process groups,
checks the resident service is already stopped, and watches host memory.
It preserves source requests, responses and historical comparison fixtures.

```sh
python3 experiments/megacapybara/unchanged-engine-translators/live_probe.py \
  --runtime /tmp/mc-unchanged-translators/zluda-v7/zluda \
  --model /tmp/mc-unchanged-translators/models/qwen3.8-27b-tiny.mcapy \
  --audit /tmp/mc-unchanged-translators/identity_audit-v2.so \
  --trace --no-graphs --short-only \
  --startup-timeout 90 --request-timeout 30 \
  --out experiments/megacapybara/results/NEW-unchanged-engine-live
```

This requires host GPU access and at least the recorded memory headroom.
All experiment servers exited, the original ELF hash remains unchanged,
and no production service or installed bundle was modified.
