# Expanded MXFP4 model, trace and default-proposal results

Release model measurements are still incomplete. Final model speedup claims are pending; partial throughput observations below are not a completed comparison.

Coverage: release 4/10, trace 5/5, default pilot 8/8. Failed cases: release 0, trace 0, pilot 0. Missing cases and raw validation errors remain explicit in [mxfp4-expanded-report.json](mxfp4-expanded-report.json).

C1/TP1; 11264 MiB GPU reserve; 114656 context capacity. Release requests use 2048-token synthetic code/prose inputs, 1024 output tokens, temperature 0.6, seed 42, top-k 40 and top-p 0.9. All five variants use default device proposals, without an enable environment variable. The order is forward/reverse across two repeats. Separate trace and debug-pilot binaries/timings are not pooled into release gains.

| Release variant | Generation TPS | Generation gain | Request total TPS | Total gain | Exact tokens / paired | Draft-count matches | Accepted / proposed |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 151.813 | pending | 139.323 | pending | reference | reference | 1651 / 2849 |
| target-only | 152.225 | pending | 139.610 | pending | 2/2 | 2/2 | 1651 / 2849 |
| draft-only | 151.950 | pending | 139.369 | pending | 2/2 | 2/2 | 1651 / 2849 |
| wide | 152.155 | pending | 139.497 | pending | 2/2 | 2/2 | 1651 / 2849 |
| dual-wide | — | pending | — | pending | 0/0 | 0/0 | 0 / 0 |

Generation TPS pools predicted_n−1 over predicted_ms; request total TPS pools output tokens over client elapsed time. Draft acceptance pools accepted/proposed counts. Token parity requires matching prompt hashes and complete token arrays, with independent validation of native stop/timing/output evidence. Two repeats provide exploratory evidence, not a statistical confidence claim.

Native component validation: 9936 / 9936 comparisons; complete_and_valid=True. At M=8, gate/up-through-down latency changes -1.44% for fused and -1.49% for dual. This approximately 1.5% narrow MLP improvement is not a whole-model gain. The fixture includes 64 target plus 5 drafter weight layers with real weights and synthetic activations; input normalization/quantization, residual folding and full scheduling are outside that timed region. See the [expanded native analysis](../mxfp4-expanded-native/analysis/README.md).

| Fresh trace variant | Dispatches | Removed vs baseline | Target interval union ms | Query interval union ms | Gated target / query dispatches | Coverage valid |
|---|---:|---:|---:|---:|---:|---|
| baseline | 3400 | 0 | 112.354 | 11.864 | 0 / 0 | True |
| target-only | 3144 | 256 | 111.975 | 11.729 | 256 / 0 | True |
| draft-only | 3360 | 40 | 111.830 | 11.526 | 0 / 20 | True |
| wide | 3104 | 296 | 112.347 | 11.675 | 256 / 20 | True |
| dual-wide | 3104 | 296 | 112.494 | 11.541 | 256 / 20 | True |

The observed baseline has 3400 dispatches; wide and dual-wide have 3104: 296 removed across four selected passes. The expected breakdown is 256 target dispatches (64 layers × four passes × one removed) plus 40 drafter dispatches (five layers × four passes × two removed). The actual DFlash baseline is GEMM → SiLU-multiply → activation quantization, not an already fused one-op path. Trace counters, kernel names and phase totals expose the executed rewrite. Completion signals perturb execution; interval sums may overlap, and any unobserved interval is not physical GPU idle. Native guard/replay validation precedes these measurements; [raw traces](../mxfp4-expanded-trace/diagnostics/) remain separate from release timings.

Default-proposal pilot: 4/4 default cases prove an absent enable environment key, actual -v debug CLI and collect logs with proposal_waits=0. Exact baseline/default token pairs: 4/4; draft-count matches: 4/4. 32-token limits: 4/4; natural EOS: 4/4. Both temperature 0 and 0.6 are exercised; debug-pilot timings are correctness evidence, not release throughput.

The implementation covers the full eligible target MLP stack and all five DFlash query MLPs; dual computes paired gate/up work from shared input. Surrounding normalization, down projection, residuals and DFlash convolutions remain in their original order. Removing or commuting them across nonlinear activation/quantization is not a valid algebraic fold. A larger kernel preserving the entire existing sequence would require a separate operator contract and parity proof. Full-loop device replay, device scheduling/admission and removal of target commit boundaries are not implemented by this MLP change.
