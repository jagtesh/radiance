# Native linear DFlash2 inference on AMD

The byte-identical MegaCapybara v1.38 Linux executable now completes the linear
DFlash2 pipeline on R9700 through ZLUDA v7 and explicit compatibility adapters.
This is a bounded single-conversation/context1024 correctness milestone, using
the publisher's complete Tiny target and genuine DFlash2 checkpoint. It is not
a claim that every native forest path or all1167 recovered entries work.

After all four original warmups, ordinary HTTP requests return exactly `HELLO`
(22prompt/3completion tokens) and a completed JSON object `{"answer":42}`
(39/12), both with normal stops. Temperature0, seed42 and thinking-off settings
are retained. Native logs record1 speculative round for HELLO and6 for JSON;
the latter averages2.00 committed tokens and1.00 draft per round. Native `/stats`
independently reports DFlash2, accepted_per_round2.0 and rows_per_round2.0.
The first two warmups each produce40 tokens in20 speculative rounds.
[Raw requests, responses, stats and milestone](../results/20261031-unchanged-engine-linear-dflash-v20/linear-dflash-milestone.json).

Both original checkpoint files and the original executable remain intact.
The original ELF retains SHA256
`8711b19ae0dc136db545e577c045b3a908195c170b6f76c975d1417a18238843`
before/after. Target and drafter source/hashes are recorded by the model and
runtime receipts; genuine native weight checksums pass. Production services
and their installed bundle were not changed.

The runtime is explicitly adapted: diagnostic hardware identity, hash-selected
transformed PTX, faithful sequential short-prefill ABI replacement, compacted
attention storage, selected attribute/stream compatibility, and real row-by-row
pitched feature-copy fallback. The latter repairs the exact ignored runtime801
that blocked v19 generation and invalidated its drafter-history inputs.
[Copy attribution and38 focused GPU checks](compatibility-progress.md#native-feature-history-copy-failure-and-multirow-repair).
[Exact active auditv23 reconstruction](../results/20261031-unchanged-engine-copy-runtime-snapshot-v1/manifest.json).
[All five active PTX archives](../results/20261031-unchanged-engine-runtime-snapshot-v1/overrides-v6.json).

Actual native history projections, original unclustered multi2 verification,
attention and compact recurrent-state commit execute. Observed FP6 history
projection outputs are finite; no audited lookup/launch or observed nonfinite
failure occurs. The original runtime's exact801 TLS setter is watched throughout
with a hardware breakpoint and never fires after the copy repair. Conditional
proposal tensors inside replayed drafter graphs are not inspected by auditv23;
its capture-safe observer correctly avoids treating recorded nodes as execution.
Successful requests and accepted-draft counters do not replace that missing
finite-proposal observation or establish full numerical/RNG parity.

The full diagnostic takes778.10seconds, including original warmups, tracing,
synchronous readback, software arithmetic lowering and debugger observation.
`throughput_valid=false`; these numbers are not a performance comparison.
Long original benchmark prompts, broad quality, actual branching forests,
sustained generation and concurrency remain separate gates.

The subsequent [context4096 branching trial](forest-milestone.md) also passes
the short HTTP checks and both original held-out prompts with64-token output
caps. Its branch/commit and captured-token evidence remain distinct from
exact same-Tiny greedy parity and broader completed-task quality.
