# RAM-first weight parking and bounded caches

Production disables persistent prepared base layouts (`layout-cache = off`). Combined LoRA
weights live separately in `cache/lora`, limited to 15 GiB across workers. Readers hold a shared
budget lock; an exclusive writer evicts by oldest use before reserving the complete new file.
A busy cache causes recomposition without persistence. The original model and adapter files remain.

Parking asks the manager's RAM pool first. Fully covered prepared groups without a file source
now park only after securing RAM or a sealed transient disk copy. The separate 15 GiB shared
`mem-spill-dir/weights` budget is a last resort. It protects live files, removes orphan copies on
allocation, checks free space, and deletes copies after restore. Reclaim of sole parked RAM copies
is transactional: if any disk backup fails, all RAM remains. The manager requires a positive
acknowledgement before releasing its chunks; the reclaim deadline is configurable (30 seconds).

Validation: the whole production tree built successfully. Configuration, bounded layout-cache,
and host parking tests passed. The complete Rust workspace passed with loopback networking enabled.
Seven GPU cases passed, with 173 checks: no backing refusal, RAM preference, disk-only fallback,
RAM reclaim to disk, partial-capacity rollback, shared-budget/orphan handling, concurrent reservations
and direct IO bounds. GPU restores checked every group against its original checksum.
The test RAM mapper was corrected to pin memfds on the GPU. The 64-descriptor Rust regression now
uses an isolated test process, avoiding descriptor consumption by unrelated parallel tests.
A sandboxed end-to-end run could not bind test listeners; it was rerun with networking enabled.

Production was stopped briefly, the two most recently used LoRA combinations (default and Realism
0.3) were moved to the new directory, and the remaining legacy layout files were removed. The
LoRA files total 13,101,301,760 bytes (12.20 GiB); 90,332,388,864 allocated bytes (84.13 GiB) were
removed. `kbench` was preserved. The latest manager and engine were restarted together.

A real Swift → Krea → Swift sequence returned HTTP 200 throughout. Swift first copied 8.73 GiB
into manager-owned RAM. Host pressure then reclaimed its 8.75 GiB chunk allocation after sealing
temporary disk copies. Restore read 8.71 GiB in 2225 ms with zero checksum mismatches across 69
groups; the deterministic answer before and after was `4`. Krea read the retained LoRA combination
from `cache/lora`. After restore the weight-spill directory contained no parking files and no
base-layout cache directory had been recreated. This is live disk-fallback evidence; the GPU tests
also exercise RAM-only restore and refusal safely.

Receipts: [cleanup](evidence/2026-11-16/cache-policy/cleanup.json),
[GPU tests](evidence/2026-11-16/cache-policy/gpu-tests-verified.log),
[Rust workspace](evidence/2026-11-16/cache-policy/manager-release.log),
[live journal](evidence/2026-11-16/cache-policy/live-journal.log).
