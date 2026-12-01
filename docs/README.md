# Documentation

[TASKS.md](../TASKS.md) is the chronological work record. [Open work](OPEN_WORK.md)
collects remaining gates and user-paused tasks. Historical reports and redundant
architecture narratives are recoverable from Git rather than kept as current guides.

| Need | Reference |
| --- | --- |
| Build, serve, models and HTTP APIs | [User guide](GUIDE.md), [Docker](DOCKER.md), [tools](TOOLS.md) |
| Installed routing, service ownership and safe inspection | [Routing](ROUTING-AND-CONFIG.md), [manager runbook](../deploy/manager/README.md) |
| Image edits, ordered references, output size and waiting | [API contract](API_REFERENCES_AND_WAITING.md) |
| Client feedback and per-model image parameters | [Pipeline feedback](PIPELINE_API_FEEDBACK.md) |
| GPU sharing and measured memory policy | [Dynamic budgets](DYNAMIC_GPU_BUDGET.md), [image reservations](IMAGE_VRAM_BUDGETS.md) |
| Image migration and paused work | [Open work](OPEN_WORK.md) |
| Decode selection and constraints | [Swift modes](SWIFT_DECODE_MODES.md), [DF16 defaults](DFLASH_DEFAULTS.md), [coupling](DFLASH_COUPLING.md) |
| Tools and MCP | [Strict tools](TOOL-CONSTRAINED-DECODING.md), [MCP](MCP.md) |
| Actual resource and request limits | [Engine](ENGINE_LIMITS_AUDIT.md), [pipeline](PIPELINE_LIMITS_AUDIT.md) |
| Conversion and supported formats | [IQR](IQR.md), [MoE four-bit conversion](MOE-W4.md), [YaRN](YARN.md) |
| Implement a current plugin | [Plugin API](PLUGIN.md), [operation contracts](OPS.md) |
| What radium took from upstream Radiance and what still differs | [Upstream sync](UPSTREAM_SYNC.md), [kernel convergence](KERNEL_CONVERGENCE.md) |

The operation table is retained because tests check it against exported schemas.
Third-party notices, model provenance, fixture instructions and evidence exclusion
markers remain with their artifacts. Recorded validation is bounded to its build,
model, configuration and workload; consult the underlying JSON/log receipts.
