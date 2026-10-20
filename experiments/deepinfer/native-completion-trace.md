# Bounded native AQL completion trace

This diagnostic uses the existing native AQL queues and pass tapes, without rocprof, per-operation profiling mode, extra barrier packets, changed header fences, or per-kernel waits. Compiled out by default. Enable a diagnostic build with `cmake -S . -B build-trace -DCMAKE_BUILD_TYPE=RelWithDebInfo -DRAD_ENABLE_NATIVE_TRACE=ON` plus the normal HIP/compiler options, then build its executable and tests. `Release` always defines `RAD_ENABLE_NATIVE_TRACE=0`, even when the option is requested. Disabled builds contain no recorder, trace environment hooks, per-packet calls, signal references or harvesting. Completion signals and timestamp harvesting still perturb execution/submission; trace-OFF runs establish performance.

Environment variables:

- `RADIANCE_AQL_TRACE_PATH=/absolute/path/trace.json`: enable and atomically overwrite this JSON on flush/stream teardown. Its directory must exist.
- `RADIANCE_AQL_TRACE_CAP=16384`: process-wide maximum captured dispatches/signals (clamped 1..262144). Signals are preallocated before scoped submission. The bound is not reset per request. Records beyond it increment `dropped`, invalidating completeness.
- `RADIANCE_AQL_TRACE_START_STEP=0`, `RADIANCE_AQL_TRACE_END_STEP=2147483647`: inclusive selected step window. Select a short steady decode interval for serving diagnostics. Backend model upload is unscoped and excluded.

Native device fixture, run by the GPU coordinator with the newly rebuilt binary:

```sh
RADIANCE_AQL_TRACE_PATH=/tmp/completion-fixture.json RADIANCE_AQL_TRACE_CAP=128 build/tests/device_test
python3 experiments/deepinfer/summarize-completion-trace.py /tmp/completion-fixture.json --output /tmp/completion-fixture-summary.json
```

`native_completion_trace_preserves_replayed_event_signal_lifetimes` issues a fresh captured fill, three replay fills with event records, then a readback and one final host event wait, and checks every output byte. Trace proof requires `valid=true`, fresh/replay/existing_completion_preserved all positive, recorded==seen==dispatch array length, unique queue/packet identities, zero dropped/pending/timestamp/initialization failures. The fixture runs only when native tapes are supported. A second invocation with cap1 must produce dropped>0 and valid=false; it tests accounting, not performance.

For a short in-model trace, add these variables to the coordinator's existing normal C1 launch (keep 11 GiB reserve and the same model/parameters). Example: cap16384 and step window20..23. Run baseline and device-proposal variant separately, each with a distinct file. A graceful process stop flushes records; stream teardown performs the existing drain and flushes again. JSON contains no prompts or generated text. Engine phase scopes distinguish target/context/query/sampler/advance/collect/draft_cache/metadata. Inline context is included in target. Scheduler metadata uses the upcoming planning cycle label; the first planning cycle is0. Only selected scoped kernel dispatches are covered; standalone barriers are intentionally not recorded.

Fresh packets receive a trace signal after tape recording, so diagnostic signal handles never enter stored tapes. Replay attaches its trace signal after the original ordering/header decision. A replay packet that already carries an event's nonzero signal retains that exact signal and header; an atomic diagnostic reference prevents the signal pool recycling it until its timestamp has been harvested. Harvesting queries completed signals at existing natural host waits and never waits on a diagnostic signal. Pending records survive faults rather than freeing signals still named by a queue.

The JSON `valid` flag means complete selected native-dispatch coverage, with no dropped/incomplete/failed timestamps, queue fault, initialization failure or foreign HIP stream usage. It does not mean an unperturbed timeline. `original_header` provides original barrier/acquire/release bits; timestamps are HSA system-clock ticks at `gpu_ticks_per_second`. Host enqueue timestamps use CLOCK_MONOTONIC nanoseconds with a different origin. Summed kernel time may overlap. Unobserved intervals can include barriers or other/out-of-scope work and must not be called physical GPU idle. The summary exposes observed interval union and span with that caveat.

The recorder was validated in prior native/inference captures. After changing build settings, run host/native fixtures and inspect both fixture coverage and a deliberately overflowing cap before using new serving traces. The Python parser passed syntax and synthetic interval/coverage/loss checks locally; no GPU workload was run by this agent.
