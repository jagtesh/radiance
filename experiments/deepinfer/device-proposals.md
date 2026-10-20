# Device-resident BLOCK proposal transport

Device-resident proposal transport is automatic for compatible requests. Set `RADIANCE_EXP_BLOCK_DEVICE_PROPOSALS=0` to select the original proposal readback route for controlled A/B comparisons; no enable flag is required. An unset or empty variable uses the automatic default. Eligibility: one hosted sequence, one rank, BLOCK trained block at least depth+1, text only, finite-temperature sampling (greedy or stochastic) with no grammar/reasoning/history penalties/logprobs; no per-op profile, DFlash fence profile, raw proposals, or skipped context. Other requests take the existing readback route. Existing target/context/query native pass recording and default GPU prefix snapshot cache remain in use.

The query selector's output is copied D2D into persistent StepSlot storage. The scheduler receives a proposal count and placeholder IDs. The next normal host-committed target batch preserves its anchor, positions, rollback metadata and KV mapping; a stream-ordered token-only advance replaces its proposal IDs before target execution. GPU acceptance and a small pinned StepSlot readback queue behind target sampling and before the existing target completion event. After that one natural wait, the engine materializes real proposal IDs into the scheduler's draft array before host acceptance/commit and checks GPU acceptance against the existing host reference. No query proposal D2H synchronization occurs on this route. This does not issue target before prior target commit and does not fuse the three pass tapes into one tape.

Identity checks bind the pending proposal to request ID, scheduler slot, card slot, context position, query step and depth. The scheduler retains the original block ownership snapshot across step planning until the next target completes. Under its lock, cancel/reap/sweep therefore cannot return request, KV or card resources while query is pending. A failed KV ensure returns an idle cycle before failure or preemption, allowing an explicit engine drain. Idle, encoder work, incompatible shape, normal stop and engine error drain pending work before closing ownership. Same-generation speculative identity mismatch fails closed rather than executing placeholder IDs. Pending IDs never become prefix snapshot token provenance: the production snapshot hook remains before query.

Validation sources: `block_proposals_patch_host_rows_and_accept_at_the_natural_completion_event` runs queued proposal patch and target acceptance for every mismatch 0..7 plus an EOG inside a matching run; host IDs are poisoned and anchor/positions must survive. The device fixture uses one final completion event (the host backend reference drains at advance calls by design). Scheduler tests exercise cancel+reap after query enqueue, across another planning cycle and premature deferred-release sweep; materialization tests reject wrong request/card identity. These fixtures have been authored, not executed by this agent.

Required parent validation: build all affected core/device/scheduler tests; run backend device fixture on native AQL; in-model C1 11 GiB-reserve A/B token arrays at 8K and 32K including natural EOS, verify-prefix caps and near max_tokens; force cancellation after query enqueue followed by immediate new request and check successful recovery and no stale IDs. With debug logging enabled, check `EXPERIMENT block_device collect ... proposal_waits=0` and drain lines. These per-step route diagnostics use `RAD_DEBUG`, so ordinary INFO serving avoids their formatting/output overhead. Compare unprofiled baseline/experiment latency and throughput with identical output token arrays. No speedup is claimed before these runs. Internal AQL completion tracing is a separate pending change.

Eligibility correction before GPU validation: the native/OAI parser installs default DRY breakers even when DRY multiplier is zero. Inactive breakers are allowed; active DRY remains refused. Finite stochastic temperatures are now permitted under the same history/grammar/reasoning/logprobs exclusions. The matrix includes a separate temperature0.6 ABBA8K group. Earlier no-op device cases are superseded, not evidence for the route.

## Offline reports and real disconnect/recovery

After the coordinator finishes the corrected matrix, run:

```sh
python3 experiments/deepinfer/device_proposals_report.py --root experiments/deepinfer/results/device-proposals
```

This pairs baseline/device by group and repeat, checks every prompt SHA and token array, reports actual EOS/limit outcomes and budget lengths, and pools request elapsed and server generation intervals rather than averaging TPS. Query collect/drain logs audit the transport route. Missing cases and errors stay explicit. Trace summaries include per-phase interval unions and query-end to next-target-start boundaries; those intervals can contain observed metadata/advance kernels and are not physical GPU idle.

The cancellation helper manages no processes or services. The coordinator first starts a matching **baseline** server and records a neutral fixed reference:

```sh
python3 experiments/deepinfer/cancel_device_proposals.py reference --url http://127.0.0.1:18080 --out /tmp/proposal-recovery-reference.json
```

Then start the matching candidate with the default device proposal route and debug logging enabled, and run:

```sh
python3 experiments/deepinfer/cancel_device_proposals.py run --url http://127.0.0.1:18080 --reference /tmp/proposal-recovery-reference.json --out experiments/deepinfer/results/device-proposals-cancellation --server-log /absolute/path/candidate-server.log --repeats 5
```

Each trial actually shuts down the streaming HTTP socket after receiving at least8 tokens and immediately submits the identical reference request, with no idle polling or telemetry between disconnect and submission. It saves socket timing, server disconnect-counter evidence, recovery prompt/token parity, stats and relevant log excerpts, including failures. A proposal drain during the isolated trial proves a held transport was drained; request-ID mapping and GPU execution at the exact disconnect boundary are not proven. The script always records that GPU timing limitation explicitly. The host ownership regression and queued device fixture complement the nondeterministic HTTP timing test.

## Wider replay boundary

This experiment implements device-resident proposal transport, not one combined target/sampler/query replay. `core/runtime/ctx.cpp` records architecture passes separately. Sampler parameters/RNG positions are staged from host output length; normal target completion and `Scheduler::commit` determine acceptance, emitted tokens, KV rollback and termination. Only then does `block_begin` derive the committed query anchor/base position and ensure KV capacity. Snapshot capture must precede query ring overwrite. Blindly joining the three tapes would replay stale state at rejection, checkpoint, cancellation, or context boundaries.

The smallest further replay experiment is fixed-shape C1 target→sampler→device-acceptance replay with parameter uploads outside capture and the existing final host readback/commit retained. It requires stable allocations and fallback at shape/checkpoint/context boundaries. It has not been implemented here. Completion traces can identify submission gaps worth pursuing; their additional signals mean they cannot establish uninstrumented production speedups.

## Default-route promotion

The route now defaults on only when the existing engine and per-request compatibility checks pass. Ineligible requests retain proposal readback; the opt-out does not alter eligibility. No additional startup state or counters are introduced. Historical experiment results remain tied to their recorded binaries and environment; fresh default-versus-opt-out model validation is required for this promotion. The existing queued-advance, materialization and cancellation ownership fixtures cover transport semantics; changing the default does not broaden their supported scope.
