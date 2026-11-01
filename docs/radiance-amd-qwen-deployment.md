# AMD Qwen3.8-27B + DFlash2 on llama-swap

The user requested the original AMD target and equivalent DFlash2 used in the
quoted benchmarks, then authorized adding it to llama-swap for real-world tests.

The downloaded artifact is the benchmark publisher's combined Radiance container:

- Target: `amd/Qwen3.8-27B-Quark-AWQ-MXFP4`, not an abliterated finetune.
- Drafter: `z-lab/Qwen3.8-27B-DFlash2`, embedded in the same file.
- Container: `StillDeadcode/qwen3.8-27b-mxfp4`, pinned revision
  `60bd4139f335205fbc120e5534329c30b691af0e` from upstream issue #113.
- File: `models/qwen3.8-27b-amd-mxfp4/qwen3.8-27b-mxfp4.rad`.
- Publisher SHA256: `a4908940c568f5f9dd24e88f46aefe9ac2ae07dfec023a2eaa1d14dcaa3df4f8`.

This is the publisher's serving conversion, not the original separate safetensors
checkpoints: AMD's MXFP4 trunk is retained, the output head is block FP8, and the
DFlash2 linears are MXFP4 with a rescored two-bit shortlist head. The publisher's
recipe, license, model card, and repository metadata accompany the file.

The profile `deploy/llama-swap/profiles/radiance-qwen-amd.json` uses the same native
release as Swift, with the native eight-row block chain, medium reasoning default,
FP8 KV, 6272 MiB GPU headroom, and a reserved critic slot. Only the model path and
served name differ. This keeps serving settings comparable; actual client requests
can override sampling and reasoning defaults.

Select `radiance-qwen-amd` at the existing port-8000 endpoint. Aliases are `qwen-amd`
and `qwen3.8-27b`. Swift remains selectable as `radiance-swift`. The routing matrix
allows either LLM alongside an eligible light image model, but never both LLMs
simultaneously. Switching models unloads the previous backend and its in-memory KV.

The previous router configuration is backed up at
`build/llama-swap/rollback/qwen-amd-20261031/config.yaml`. Restore that configuration
and restart the router only when a rollback is authorized. Neither Swift's model
nor its profile is replaced.

Download checksum, metadata inspection, live smoke response, and process receipts
are kept in `results/dflash/20261031-amd-qwen-deployment/`. A smoke response does not
establish acceptance improvements or sustained throughput. Publisher TP1 numbers
are 77 tok/s prose and 164 tok/s code, illustrating workload dependence.

Sources:
- https://huggingface.co/StillDeadcode/qwen3.8-27b-mxfp4
- https://codeberg.org/StillDeadcode/radiance/issues/113
