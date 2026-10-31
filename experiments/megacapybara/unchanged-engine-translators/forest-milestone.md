# Native branching forest trial on AMD

The byte-identical MegaCapybara v1.38 executable now completes ordinary HTTP
HELLO and JSON42 requests with a real branching DFlash2 path on R9700. It uses
the genuine complete Tiny target and DFlash2 checkpoint, context4096 and one
conversation, through explicitly adapted ZLUDA/PTX support. Both original
held-out prompts also complete64-token capped responses. Exact same-Tiny
greedy comparison and the shared launcher live smoke remain pending.

The first native long warmup verifies a16-node nonchain tree with parents
`[-1,0,1,2,3,4,5,6,0,8,9,10,7,12,13,14]`. Original compact state commit selects
`[0,8,9,10,11]`, an alternate, noncontiguous path; its recorded metadata has no
invalid parent/path and the real launch succeeds. Accepted-token call stacks
observe both original `Engine::round_forest` and `Engine::round_tree`. One
conversation reaching both methods does not establish multi-conversation batching.

After all four original warmups, HTTP returns exactly `HELLO` (22prompt/3output)
and a completed `{"answer":42}` (39/12), each with normal stop. JSON uses two
native speculative rounds, averaging six committed tokens per round; native
stats independently report accepted_per_round5 and rows_per_round7. This is
useful speculation on the fixture, not an always-rejecting drafter.

The existing held-out greedy coding prompt completes its2045-token prefill
and64-token capped response, with13native speculative rounds. Its output is
coherent task-specific reasoning and stops at the cap. It is not a completed
coding answer, full1024-token benchmark, broad quality gate or performance result.
The original prompt/sampling settings are retained; only model selection and
output cap differ from the historical Radiance request. Exact same-Tiny target-only
comparison is a separate pending gate. The sampled held-out fixture also
completes2052prompt/64reasoning tokens, normal length stop, with14native
speculative rounds. Both retain the historical prompts, temperature/top-k/top-p
andseed42, with output capped64 instead of1024. The temperature1 request
uses HTTP sampling while native sampled-tree mode is explicitly disabled;
this does not establish sampled-tree serving.

[Strict post-shutdown milestone receipt](../results/20261031-unchanged-engine-branch-tree-v21/forest-milestone.json).
[Raw native trial, requests, responses and accepted tokens](../results/20261031-unchanged-engine-branch-tree-v21/).
[Original tree/alternate commit evidence](../results/20261031-unchanged-engine-branch-tree-v21/tensor/forest-commit-1.json).
[Byte-pinned auditv24 and new full012 storage adaptation](../results/20261031-unchanged-engine-forest-runtime-snapshot-v1/manifest.json).
[Restored forest launcher CPU identity proof](../results/20261031-unchanged-engine-launcher-forest-parity-v2/receipt.json).

The profile explicitly uses draft budget15, draft length0, sampled-tree flag off,
original `MEGACAPYBARA_DN_SPLIT=0`, unclustered multi verification and outer
PREFILL_CHUNK16. A positive draft length would bypass native forest routing;
positive draft budget alone is not proof of actual branches. The native scheduler
may adapt its budget; the observed parent tables and commits establish what ran.
The selected cap16 storage change retains the original arithmetic/commit and
has independent whole-kernel gates for all active row counts1..16.

The accepted-token observer reads original `Engine::handle` arguments and native
ordinals through hardware breakpoints, including stop IDs. It changes no model,
code or tensor. The runtime remains explicitly modified: hardware identity,
selected PTX transforms, faithful prefill ABI substitution, real launch/attribute
and pitched-copy adaptation. Original ELF/checkpoint bytes stay intact. Working
selected paths do not mean all1167 recovered kernels or all engine modes work.

Tracing, synchronous readback, software arithmetic and debugger observation are
enabled. Every timing is diagnostic, with `throughput_valid=false`. Pending
work includes exact greedy parity, sampling/RNG parity against NVIDIA, completed
long tasks, sustained/concurrent quality and unselected native routes. The
foreground launcher's shared live smoke is also still pending; its CPU identity
proof is not a substitute for that test.
