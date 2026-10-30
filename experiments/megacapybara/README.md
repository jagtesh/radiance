# MegaCapybara inspired Radiance experiments

Current evidence policy, 2026-10-30: documentation-inferred E1–E5 experiments are
**inconclusive and excluded** from current conclusions. Their workstreams are
**pending / not tested against recovered code**, not established wins or failures.
The [corrected project status](../../docs/megacapybara-experiment-plan.md#current-status-and-evidence-rule--2026-10-30)
supersedes the historical narrative below. Keep raw receipts, but do not reuse
their gain, rejection-attribution, calibration or forest-yield claims.
Use [recovered PTX](ptx-port/README.md) and the [current integration record](mcproto/README.md)
for bounded recovered-code evidence. A deployment fact is not proof of MC parity.

Production update, 2026-10-30: the operator requested promotion after E5. TP1 Qwen DFlash2 coupling is now automatic, with no feature flag; see the [deployment and validation record](../../deploy/radiance-update/dflash2/README.md). Historical E5 receipts still describe the earlier default-off experimental builds. The [Linux binary investigation](binary-inspection.md) now includes recovered [headers, PTX debug text and tested CPU adapters](recovered-v1.38/README.md).

The [research](../../docs/megacapybara-bandwidth-research.md) and [plan](../../docs/megacapybara-experiment-plan.md) define the hypotheses. `run.py` audits an already resident server and measures a bounded C1 baseline. It never restarts services, unloads a model, resets production prefix caches or executes generated tools.

First results: [live baseline, route audit and greedy diagnostics](results/20261029-e0-report.md). The sampled medium-reasoning baseline pools at 79.05 tokens/s; a separate greedy/no-thinking code diagnostic reaches 160.86. Both have approximately 32 ms rounds, making reasoning-segment proposal yield the first investigation priority.

Agent batch: [E2 load-lookahead results](results/20261029-e2-report.md). All 256 native parity cases passed, but balanced repeated timing showed no gain; the candidate remains disabled. `native_serial.py` runs small model-free/native fixtures under the same lock, checks the resident remains idle, and retains child output plus before/after receipts. It supports direct, non-forking fixture executables only.

The [E3 runbook](E3-runbook.md) records the diagnostic build, exact launch settings, tiny copy-test gate, log interpretation and coordinated reload/restore requirements. `first_rejection_report.py` parses synthetic diagnostic stderr without a GPU; malformed or duplicate records invalidate the report. Run the offline suite with `python3 -m unittest discover -s experiments/megacapybara -p 'test_*.py'`.

[E3 full-model results](results/20261029-e3-report.md): 78–82% of reached first rejections have the target token in the retained 16. Unary-only selection is not a general win: sampled pooled +3.57%, greedy −7.45%, with changed output messages and no sustained claim. The original production service was restored and both experimental knobs remain disabled by default.

[E4 selector-calibration results](results/20261030-e4-report.md): scaling the learned edge term did not generalize. Reducing selector width from 16 to 8 produced a measured +1.17% pooled gain over eight 1,024-token sampled/greedy cases, including +10.02% on sampled thinking, but regressed sampled prose by 4.43%. K=8 remains a default-off, workload-sensitive candidate; production stays at K=16.

The later [direct DFlash2 comparison](../../docs/megacapybara-bandwidth-research.md#direct-dflash2-comparison-2026-10-30) identified a larger implementation gap: the pre-E5 default used deterministic proposals and target-token agreement, while the open upstream reference samples conditional selector distributions and uses probability-based rejection/residual verification. That led to [E5](results/20261030-e5-report.md): initially a separate top-16, default-off `RADIANCE_EXP_DFLASH_COUPLE=1` path, subsequently promoted as above, with actual conditional Q publication, probability-based verification and issue-ahead-safe binding. Greedy behavior is retained. MegaCapybara's full sampling internals remain unaudited despite newly recovered binary inspection data.

The [E5 runbook](E5-runbook.md) covers build/native/CPU gates and the serialized `logic_window.py` batches. `forest_reference.py` and `forest_shadow.py` test primary-plus-alternate paths using target probabilities replayed on each branch's own prefix; shadow yield is not parallel serving TPS. The [smallest real forest implementation brief](forest-implementation-brief.md) identifies parent-aware attention/KV, anchor-factor GDN replay, convolution and path-commit work that remains necessary.

The lead owns GPU execution. Builds may run in parallel, but every GPU experiment must hold `/tmp/radiance-gpu-experiments.lock`; this runner acquires it nonblocking for the whole run. Other clients do not honor that advisory lock, so the runner also refuses a busy server and rejects intervals in which another request completes.

Current live discovery on 2026-10-29 differs from the originally selected no-critic profile: the resident process uses `build/critic-2k/bin/radiance` and `radiance-swift-with-critic.json`. It declares two physical slots, one normal and one critic. The retained MXFP4 fusion guards require `g.max_seqs == 1`. Verify the live `/graph` before attempting E1; an absent fused op makes an environment-toggle comparison a no-op.

Run on the GPU host, with a new output directory:

```sh
python3 experiments/megacapybara/run.py audit \
  --out experiments/megacapybara/results/live-route-audit
python3 experiments/megacapybara/run.py baseline \
  --contexts 2048,8192 --kinds code,prose,thinking,tool \
  --max-tokens 1024 --temperature 1.0 \
  --out experiments/megacapybara/results/live-e0-baseline
```

Requests use the native chat template and medium reasoning. Prompt lengths are calibrated through the server's chat token-count endpoint. Prefix caching is disabled only for these benchmark requests. Output limits may truncate a reasoning block or tool call; completion status and tool schema checks are recorded separately from generation rate. The chat API does not return native token IDs, so this baseline does not claim token-ID parity. Whole-request scheduler-counter deltas are charged proxies that include prefill/tail effects, not isolated kernel timings.

`--reasoning-effort none --temperature 0` is supported for an explicitly separate answer-generation diagnostic. It changes the workload; never include it as evidence that a kernel or production setting got faster.

All selected graph kernels are read from the winning device bands, never `device_considered`. Route summaries establish declaration and selection, not GPU timing traces. The model hash is copied from the existing conversion receipt and explicitly identified as such. Saved process identities hash the mapped executable and plugin paths on disk without dumping ambient environment or credentials.
