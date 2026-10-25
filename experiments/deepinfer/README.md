# Radiance and DeepInfer experiments

Historical Radiance 1.3 measurements and experiment controls. The 1.12 rebase
retains reviewed production features and replaces or archives other paths; see
[the feature audit](../../docs/RADIANCE-REBASE.md). These results do not validate the new engine, and
old experiment environment switches are not supported 1.12 ablations.

GPU cache promotion: the latest compatible draft snapshot per conversation is now GPU-resident and enabled without flags. See [promotion validation](results/gpu-promotion/README.md). Earlier benchmark sections describe the historical experimental build.
The source comparison and investigation plan is in [the saved plan](../../docs/deepinfer-radiance-optimization-plan.md). Read the [efficacy audit](../../docs/deepinfer-experiment-audit.md) and [corrected C1 follow-up results](../../docs/deepinfer-followup-results.md) before interpreting the [original measurements](results/README.md). The [follow-up measurements](results/followup/README.md) preserve full configured context and 11 GiB headroom; high-concurrency results from the original suite are not deployment recommendations.

## Ownership and execution

Three subagents created draft, scheduler and kernel experiments in parallel. GPU execution is owned by the root runner and is sequential. Experimental controls are default-off `RADIANCE_EXP_*` environment variables. The normal deployed binary and plugin directory are preserved; experimental binaries are built separately in `build-deepinfer/`.

- [Draft stage instrumentation](draft-experiments.md)
- [Scheduler and cache ablations](scheduler-experiments.md)
- [Sampler and kernel components](kernel-experiments.md)
- [ComfyUI coexistence](comfy-experiments.md)

## Reproduce serving measurements

Run on the GPU host with permission to control the two services. `suite` checks that both queues are idle, captures service state, temporarily stops ComfyUI and Radiance, runs each experiment server on loopback port 18080, then restores the previously active services, including simultaneous operation. SIGTERM and Python exceptions trigger cleanup. Do not run two suites or a component benchmark concurrently.

```sh
python3 experiments/deepinfer/bench.py live \
  --out experiments/deepinfer/results/shared-original-baseline --requests 9
python3 experiments/deepinfer/bench.py suite \
  --binary build-deepinfer/bin/radiance --home build-deepinfer/radiance_home \
  --matrix experiments/deepinfer/config-matrix.json \
  --out experiments/deepinfer/results/config
python3 experiments/deepinfer/bench.py suite \
  --binary build-deepinfer/bin/radiance --home build-deepinfer/radiance_home \
  --matrix experiments/deepinfer/experiment-matrix.json \
  --out experiments/deepinfer/results/experiments
python3 experiments/deepinfer/report.py
```

The optional original-binary case expects a preserved executable and dereferenced plugin tree at `artifacts/original/`. Large binaries/build outputs are ignored; commands, source changes and measurements are retained. A completed case is skipped when its `summary.json` exists. Use a fresh output directory for independent repetitions.

Each case saves flags and experiment environment, executable hash, service state, server logs, before/after server statistics, sampled VRAM, request token arrays, output text, stream burst arrival times and aggregate measurements. Prompts are neutral generated workloads with server-tokenizer-calibrated lengths. These synthetic requests are not a replay of private production traffic. The `json` workload is constrained only in cases that explicitly supply `json_schema`.

P95 with nine requests is the maximum observed value. Cases are exploratory and ordered; repeat paired finalists before attributing small changes to an optimization. Use numerical comparisons for changes to batch/verification geometry. A short fixed-seed text match alone does not establish model quality or distribution correctness.

## Production state

The shared profile preserves 11 GiB GPU headroom and one LLM sequence. The original dedicated profiles tested more concurrency and memory placement while ComfyUI was stopped. Corrected follow-up profiles use one sequence, max context 114656 and 11264 MiB headroom throughout. Restoring the original services does not install or enable experimental settings. The saved ComfyUI template currently offloads text encoding but performs VAE decoding locally; the active-diffusion harness requires explicit acknowledgement of that profile or a compatible remote-VAE API graph.

## Final sampler, device transport, timeline and MXFP4 results

See [the consolidated results](../../docs/deepinfer-fusion-results.md). Default sampler fusion is deployed; device proposal transport and MXFP4 fusion remain experimental. Native completion tracing now provides validated, bounded inference dispatch timestamps. Invalid/no-op attempts are retained separately and excluded from the final comparisons.
