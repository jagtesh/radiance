# Recovered forest, scheduler, RoPE and drafter work

Follow-up: [native host glue recovery](host-glue-recovery.md) adds 61-body
inspection, five dispatch tables, editable orchestration, and 1,993 direct
native CPU comparisons, including selected-tap/history/state/KV commit order.

The initial evidence recorded on 2026-10-30 concerns isolated operations. A complete
forest inference route has not been integrated or validated in Radiance.

Native Tiny target-only, linear DFlash and branching-forest HTTP gates
now pass through explicit AMD compatibility adaptations. Branching-forest
generation also completes both held-out long prompts; paired target-only
validation remains in progress.
The offline [`compare_native_greedy.py`](compare_native_greedy.py) requires
complete accepted-token observations and identical checkpoint/request settings
for a subsequent same-Tiny target-only versus speculative comparison. It also
requires successful final cleanup, no caught runtime801 and unchanged final
original/isolated executable identities. A baseline using the explicit warmup
override must also prove unchanged Engine/Settings snapshots, retained context
and the original history-reset return. Its thirteen
evidence-validation tests pass; they are synthetic host tests and establish no
inference parity. The first native branching warmup now completes 40 tokens,
with all accepted IDs observed in order. Live call stacks reach both original
`round_forest` and `round_tree`; one 16-node tree commits the noncontiguous path
`[0,8,9,10,11]`, whose parent links validate. All four warmups subsequently
complete. Forest-enabled HTTP checks return exact HELLO and JSON42 with normal
stops and complete accepted-token captures (3 and 12 tokens including EOS).
The held-out greedy coding request (2,045 prompt tokens) and sampled request
(2,052 prompt tokens, temperature 1, top-k 20, top-p .95, seed 42) each complete
their 64-token output cap. Both outputs contain coherent task-specific reasoning;
the cap prevents treating either as completed-task quality evidence. Complete
accepted-token captures match the response token counts and ordinals, with no
observer, launch, runtime-801 or tensor errors in the final scans. The coding
request's accepted-token stacks reach both original forest and tree rounds.
The native profile explicitly sets `--no-draft-tree-sampled`; its sampled
request therefore does not establish native sampled-tree child policy or
end-to-end equivalence of the separately tested seeded HIP reconstruction.
Paired target-only token parity remains pending.
This is not a throughput result.
[Interim warmup evidence](results/20261031-native-forest-warmup-observation-v1/receipt.json).
[HELLO response](results/20261031-unchanged-engine-branch-tree-v21/hello-response.json),
[JSON response](results/20261031-unchanged-engine-branch-tree-v21/json-response.json).
[Final forest milestone](results/20261031-unchanged-engine-branch-tree-v21/forest-milestone.json).
The final capture-aware inventory maps 37 named launch submissions to seven
recovered modules with no unmapped names. This records observed routes, not
kernel numerical coverage, completion counts or a pipeline percentage.
[Final route inventory](results/20261031-native-route-inventory-v21-final-v2/receipt.json).
An independent offline audit validates all 23 recorded commit metadata objects:
15 contain branches and six select a noncontiguous path. Every selected path
starts at the root, contains unique in-range rows and follows recorded parent
links. This validates the captured metadata structure; it does not independently
read GPU state or prove every serving round's commit arithmetic.
[Commit metadata audit](results/20261031-native-forest-commit-audit-v1/receipt.json).

## Full PTX recovery

The original scan recovered 96 kernel entries from 15 uncompressed CUDA ELFs'
debug PTX sections. That was an incomplete inventory. NVIDIA's official
`cuobjdump --dump-ptx` decompresses **22 fatbin PTX modules containing 1,167
distinct entries**, including all 96 previously recovered entries and **1,071
additional entries**. Repeated module basenames belong to different model
families; extracting all files into one directory silently overwrites them.
The recovery script instead parses the complete dump into numbered modules.

[`recover_full_ptx.py`](recover_full_ptx.py) pins the unchanged original ELF,
hashes the extractor and dump, preserves module identifiers and instructions,
compresses each complete PTX module with XZ, and checks that no previously
recovered kernel is lost. The compact, durable result is
[`recovered-full-v1.38/manifest.json`](recovered-full-v1.38/manifest.json).
Original C++ source is still not recovered. The additional kernels cover target
decode operations, attention prefill, Flash kernels and MX GEMV specializations.

Official CUDA 13.4.1 component manifest:
`https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.4.1.json`.
The isolated tools under `/tmp/radiance-re-tools` are version 13.4.49:

| Component | Archive SHA256 |
| --- | --- |
| cuobjdump | `97375baa5456aba6fd55385d7303acf887bfda0597d8e88c6b5c0db43fb7ee1e` |
| nvdisasm | `622619236e0965fdb7a4407d5899afd1560c6f26e9d06a16cdeb2fe58af2e1f8` |

The earlier v6 translation matrix remains **81 callable / 15 failed out of the
original 96 entries**, a compiler/load result, not an execution result. Eight
selected additional entries now translate and resolve with official ZLUDA
v7-preview.19: two model variants each of RoPE, deterministic/stochastic
tree construction, DeltaNet state commit, plus two Flash commit kernels.
Their instructions and PTX headers were not edited.
[Eight-entry receipt](results/20261030-full-ptx-forest-v7/receipt.json).
Commit kernels in that receipt have not yet been executed for correctness.
All 15 earlier failures also persist with v7, including when using the complete
fatbin PTX rather than debug text. They return a missing-function result after
module load; this is not yet a precise unsupported-instruction diagnosis.
[Debug-text retry](results/20261030-ptx-failed-retry-v7/receipt.json),
[full-PTX retry](results/20261030-full-ptx-failed-retry-v7/receipt.json).

## Executed editable AMD components

[`ptx-port/forest_support.hip`](ptx-port/forest_support.hip) supplies editable
HIP reconstructions. Tests load the original translated AMD code objects
**directly through HIP**, with no CUDA or ZLUDA libraries mapped, then compare
the original and reconstructed kernels to independent CPU calculations.
Every device allocation has 256-byte guards; immutable inputs and output tails
are checked. No performance claim follows from these tests.

| Component | Final cases | Established scope |
| --- | --- | --- |
| Drafter block embedding | 9 | 2048/2560/5120 hidden widths, 1/3/15 sequences, BF16 anchors and FP32 mask rows |
| Drafter convolution finish | 2 | 5120 width, dyadic values, original FP32 add/FMA order |
| MTP row gather | 12 | 2048/5120, counts present or absent, multiple sequences |
| MTP catch-up gather | 18 | 2048/5120, 1/3/8 steps, accepted rows and bonus tokens |
| DeltaNet convolution ring | 64 | m35: 8192 channels / 12288 source stride; generic: 10240 / 16384; 0–33 source rows and ring wrap |
| Flash convolution state | 8 | Last three history rows, 0–33 source rows |
| MXFP8 quantization | 12 | Finite FP32 inputs, signed zero, E8M0 scale boundaries and E4M3 nearest-even bytes |
| Best-first draft tree | 90 | Two model families, 0/1/2/7/15 child budgets, flat/single-path/random scores, three score factors, stochastic reorder disabled |
| Seeded child reorder | 270 | Two model families, three score families, five budgets, three 64-bit seeds and three reorder score factors; exact whole-buffer original/HIP/CPU agreement |
| RoPE table | 48 | Two families, regular/ragged rows, explicit three-axis positions or table positions, optional base offset, bases 10000/10000000, scaling 1/4 |

All **125 support cases** and **90 tree cases** pass exact whole-buffer checks.
All **48 RoPE cases** match original versus reconstructed GPU outputs exactly;
maximum error versus independent CPU trigonometry is `2.9103830456733704e-11`,
inside the predeclared absolute bound `2e-6`. This does not establish bitwise
equivalence for arbitrary inputs, NVIDIA execution or every transcendental.

[Support receipt](results/20261030-forest-support-gpu-final/receipt.json),
[tree/RoPE receipt](results/20261030-forest-recovered-gpu-v1/receipt.json).
Host regression suites also pass: 59 experiment tests and eight selector-port
tests; Python compilation and Git whitespace checks pass.
The earlier v2 support failure exposed an incorrect assumption that the m35
ring had the generic family's dimensions. It is preserved and corrected in
both the port and independent fixtures. No model failure is attributed to it.

The tree reconstruction now covers deterministic best-first construction and
the original kernel's seeded Gumbel-based child reordering. On 2026-10-31 the
separate `mc-forest-support-stochastic-v1.so` passes 270 seeded cases against
both original translated kernels and an independent CPU reference, with exact
whole-buffer agreement, immutable inputs and allocation guards intact. Its
90 deterministic tree and 48 RoPE regression cases also pass. This binary is
not installed in a serving route. The serial constructor is a correctness
baseline, not a tuned forest implementation.
[Seeded comparison receipt](ptx-port/results/20261031-tree-stochastic-gpu-v1/receipt.json).

The recovered reorder preserves admitted parents, depths and ancestor masks,
then visits parent nodes in order. It draws a seeded Gumbel score for each of
the 16 possible children and assigns distinct candidate IDs to that parent's
admitted child slots in descending score order, breaking score ties by lower
candidate ID. A parent's candidate ID may already have changed when its own
children are processed. Table bytes `2648`, `2652` and `2656` carry a separate
FP32 score factor and the low/high seed halves; the admission score factor at
byte `2660` remains separate. The `--stochastic` comparison adds 270 cases
against the original translated kernels, alongside the deterministic and
RoPE regression fixtures. This is component equivalence on AMD, not a claim
about NVIDIA transcendental results, upstream seed lifecycle or serving parity.

Reproduce the device comparison (use a fresh output directory and the GPU lock):

```sh
LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib \
  flock -n /tmp/radiance-gpu-experiments.lock \
  python3 experiments/megacapybara/ptx-port/forest_recovered_probe.py \
  --native /opt/radiance/build/mcproto-integration/mc-forest-support-stochastic-v1.so \
  --stochastic --out /tmp/mc-stochastic-tree-comparison
```

## Native host recovery

Ghidra 12.2 with Temurin JDK25 produced inspection pseudocode for **36 selected
native methods**: forest/tree rounds, admission and scheduling, cost estimates,
forest verify/commit, drafter context/history, and RoPE launch wrappers.
[`recover_native_forest.py`](recover_native_forest.py) records exact ELF symbol
extents, native body hashes, disassembly and direct calls.
[`RecoverForest.java`](RecoverForest.java) bounds imported functions by those
extents and applies seven manually audited scheduler prototypes. Ghidra's
image base is `0x100000`; report offsets below are original ELF offsets.

[Final inspection receipt](results/20261030-native-forest-recovery/decompilation-receipt.json),
[pseudocode](results/20261030-native-forest-recovery/decompiled-v3),
[toolchain provenance](results/20261030-native-forest-recovery/toolchain.json).
Decompiler output is not recovered author source or a portable class ABI.
Indirect calls, inferred types and cold exception paths need assembly checks;
the earlier untyped output and failed Java-API attempt remain in the record.
These methods were not executed through a reconstructed Engine object.

### Forest metadata and commit

Observed in `Decoder::verify_forest` at `0x222240`, cross-checked against native
assembly and corroborated by newly recovered PTX indexing:

- 1–15 sequences, 1–16 nodes per sequence, at most 120 total rows and the
  decoder's declared row capacity. Slots must be distinct and valid;
  `context + node_count` must fit the context limit.
- Each sequence starts with parent `-1`; later parents are nonnegative and
  strictly earlier local nodes. Depth is parent depth plus one. Ancestor masks
  include the node itself and all parents.
- Observed `VerifySeq` carrier is 16 bytes: int32 slot, int32 context position,
  64-bit token pointer. This does not recover the entire decoder layout.

Offsets in the observed forest scratch table:

| Byte offset | Observed contents |
| --- | --- |
| `0x000` | 15 sequence context positions |
| `0x03c` | 15 sequence slots |
| `0x0b4` | 15 sequence state indices |
| `0x0f0` | Active tree-sequence bit mask |
| `0x0f4` | 120 local depths |
| `0x2d4` | 120 local parents |
| `0x4b4` | 120 local ancestor masks |
| `0xa68` | 16 cumulative sequence row offsets |
| `0xaa8` | 120 row-to-sequence indices |

The host chooses graph buckets 8 or 16 by maximum per-sequence node count,
with a key `-((sequence_count << 8) | bucket)`.
`commit_forest` (`0x21cdb0`) checks a selected path starts at node zero and
every next node has the previous node as its recorded parent. It stages
16 local indices per sequence, compacts selected hidden-tap rows, and invokes
state/KV commit. A generic flat-prefix increment cannot substitute for this.
`commit_path` (`0x21c8c0`) has corresponding single-tree validation and KV
compaction. Radiance's earlier branch attention/GDN fixtures are supporting
components; none of this host forest protocol is enabled in serving yet.

### Scheduler

#### Native route selection (2026-10-31)

The pinned original ELF's `Engine::set_draft_len` at `0xe2840` stores the
requested length at `Engine+0x3a98` (`0xe286f`). Zero takes the automatic/tree
graph-preparation branch; a nonzero value prepares the linear `length+1`
row route. This option does not simply constrain forest depth.

The original `Engine::round` confirms the distinction: reads at `0x10c77a`
and `0x111782` bypass tree eligibility for a nonzero length. The gate at
`0x1106f2` requires a positive tree budget (`Engine+0x3a9c`), and the test at
`0x110702` diverts a nonzero linear length away from the forest route.
The direct forest call is at `0x10c36d` (`round_forest`, `0xff810`); the
separate single-tree call is at `0x10cd2f` (`round_tree`, `0xfcad0`).

A native forest test must therefore omit `--draft-len` or explicitly use
zero, and must verify actual branching metadata and path commit. Merely
passing `--draft-tree 15` alongside `--draft-len 1` does not establish forest
execution. These assembly observations establish routing, not that all
other eligibility conditions pass for a particular request. The sampled
tree flag has separate temperature/control conditions and is not inferred
from this length field.

The requested tree budget also does not prove the executed row count.
`round_tree` reads the presence-based `MEGACAPYBARA_TREE_FIXED` switch (original
string at `0x6000af`). When absent, it calls `choose_tree_nodes`, which initially
explores budgets with fewer than two samples, starting at one. When present,
it uses `Engine+0x3a9c` directly. Setting this environment variable to the string
`0` still enables the switch. Actual node counts must come from live metadata;
a fixed-budget test is a distinct setting from the native adaptive scheduler.

Observed methods are now available for grounded reconstruction:
`round_prior` (`0xdd380`), `lin_cost` (`0xdd3c0`), `round_cost` (`0xdd440`),
`forest_wide_cost` (`0xddd20`), `note_round` (`0xddda0`),
`costr_est` (`0xde2a0`), `choose_ragged` (`0xdeb30`),
`choose_drafts` (`0xdf4e0`), and `choose_tree_nodes` (`0xdff70`).

The fallback cost formula is
`11 + 0.55 * sequences + 0.17 * max(rows - 16, 0)`.
The native constants are read directly from pinned ELF rodata. These are
upstream priors in its timing model, not measured AMD costs. Ordinary and
wide-forest tables are distinct, clamped by sequence count and 8-row bucket;
the forest fallback multiplies ordinary cost by `1.03`. A separate row-cost
table interpolates nearest measured neighbors. Observation updates include
warmup suppression and asymmetric smoothing/outlier treatment. Some routes
depend on decoder virtual capabilities. Recovered pseudocode does not yet
establish a tested portable scheduler or an appropriate AMD policy.

### RoPE and drafter history

The target RoPE kernel is recovered for both model families. It writes 32
FP32 `(cos, sin)` pairs per row. Base frequency uses double arithmetic
`base ** (-2 * lane / 64)`. It supports optional explicit three-axis positions
(axis `lane % 3`), regular or ragged row mapping, an optional per-sequence
base offset, and YaRN frequency/magnitude scaling. The position mapping must
follow the actual branch depths when connecting the forest; a matching RoPE
kernel alone does not prove host position wiring.

Native `dflash::prepare` (`0x456e90`) separately initializes 64 **FP64** inverse
frequencies as `exp(-(2*i/128) * log(10000000))` and uploads 512 bytes to the
drafter constant. A zero-initialized recovered module does not contain that
runtime initialization automatically. Drafter context/block kernels and the
target RoPE table are different operations.

`Drafter::context_update` (`0x2375f0`) checks that target hidden taps exist and
that exactly five target layers are tapped. It records a target-stream event,
waits on the drafter stream, and copies one 360-byte draft table from a
256-slot host staging ring. It caches context graphs for up to 64 rows;
larger batches call the context enqueue route directly.
`enqueue_context` (`0x236780`) quantizes rows of five 5120-wide target taps
(25600 features), projects them through drafter weights, normalizes, and
builds per-layer 2048-wide drafter context K/V, choosing GEMM versus GEMV
according to batch size. Existing Radiance formats must be adapted at these
operation boundaries, not assumed binary-compatible with upstream storage.

`add_context_rows` (`0x237c50`) shows a six-plane, stride-15 int32 table:
360 bytes in total. It fills planes at `+120/+180/+240/+300` from explicit
slot/position/history/source-row inputs; exact parameter semantics still need
combined host/PTX checks. `save_context` and `restore_context` are recovered
at `0x236430/0x2365e0`. Their complete interaction with accepted-path tap
compaction, eviction and Radiance history watermarks remains to be integrated.

## Reproduction

Run GPU commands only with the shared lock and a GPU-visible process. Use a
fresh output directory per probe. From `/opt/radiance`:

```sh
python3 experiments/megacapybara/recover_full_ptx.py \
  --cuobjdump /tmp/radiance-re-tools/cuda_cuobjdump-linux-x86_64-13.4.49-archive/bin/cuobjdump \
  --out /tmp/mc-full-recovery-new

/opt/rocm/core-10.0/bin/hipcc -O3 -std=c++20 --offload-arch=gfx1201 \
  -ffp-contract=off -fPIC -shared \
  experiments/megacapybara/ptx-port/forest_support.hip \
  -o build/mcproto-integration/mc-forest-support.so

LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib \
  flock -n /tmp/radiance-gpu-experiments.lock python3 \
  experiments/megacapybara/ptx-port/forest_support_probe.py --out /tmp/mc-support-new

LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib \
  flock -n /tmp/radiance-gpu-experiments.lock python3 \
  experiments/megacapybara/ptx-port/forest_recovered_probe.py --out /tmp/mc-tree-rope-new
```

## Remaining implementation

Finish paired native token parity and broader task validation. For Radiance,
map the remaining host child-generation and queue policies and connect branch
positions, target taps, drafter history, KV and GDN state in one serving round.
Preserve the current linear verifier as the reference while comparing any
alternative subsystem. Native Engine startup
experiments are recorded separately in the
[unchanged-engine translator report](unchanged-engine-translators/README.md).
