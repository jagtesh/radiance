# Dynamic GPU budget validation

The implementation and operational limits are described in
[the deployment guide](../../docs/DYNAMIC_GPU_BUDGET.md).

Primary correctness receipts:

- `native-tests.log`: memory, scheduler and server suites.
- `python-tests.log`: 81 inference tests.
- `router-build.log`, `router-context-tests.log`: patched router suites/race checks and explicit dynamic metadata tests.
- `final-active-parity-and-public-context.json`: identical greedy output across active physical shrink; public/native context shrink and restoration.
- `context-drain.json`: unsafe shrink, draining admission, completion and smaller-context rejection.
- `final-public-image-budget.json`, `final-image-unload-restoration.json`: image-driven context and KV changes/restoration.
- `text-only-mode.json`: text-only catalog and image rejection.
- `release-manifest.json`, `router-release.json`: immutable binaries and build identities.

Agent performance qualification uses actual inference input counts, all tool schemas enabled, distinct domains, `cache_prompt: false`, and zero cached-token checks. The parent arrives ten seconds after the children.

- `asymmetric-input-calibration.jsonl`: actual input usage calibration.
- `final-tool-enabled-parent-children.json`: interleave 1 failed the 30 tok/s floor at eight and twelve requests.
- `final-interleave4-parent-children.json`: twelve requests still failed the floor; initial eight-request row invalid due startup connection failures.
- `final-eight-parent-children.json`: exact final eight-slot Swift profile; both runs pass the floor.
- `final-eight-qwen-parent-children.json`: exact final eight-slot Qwen profile; passes the floor.
- `final-deployment.json`: final live services, full memory/context restoration, default model and binary hashes.

Earlier short-prompt receipts describe narrower workloads and cannot qualify long agent inputs. The tool-disabled `final-varied-agent-overhead.json` and interrupted `final-parent-children.json` overestimated overhead from tokenizer-only counts and are explicitly superseded. The early `concurrency-swift*.json` and `gpu-resize.json` used an incorrect window-pool shrink and are excluded. `preliminary-router-unapplied.log` predates successful patch application and is not feature evidence.

Image tests are bounded 512x512/four-step checks. Krea, Moss, Qwen Image, Krea Edit and Qwen Edit passed. The first Qwen Edit attempt used an unsupported explicit size; corrected reference-derived size passed. Z-Image failed before diffusion because its configured `qwen_3_4b.safetensors` encoder is missing. High resolution and arbitrary LoRA combinations remain unqualified.
