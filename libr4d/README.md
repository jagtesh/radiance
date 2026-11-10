# libr4d

RDNA4 (gfx1200/gfx1201) GPU kernels. Build and contribution commands below describe the current
source interface; historical tuning reports are consolidated in
[TASKS.md](../TASKS.md). Operation contracts are in
[OPS.md](../docs/OPS.md); plugin interfaces are in [PLUGIN.md](../docs/PLUGIN.md).

## Building

libr4d builds inside radiance's tree (see `build.sh`) or on its own against an installed radiance
(`cmake -S libr4d -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`). It is skipped when the build
targets no gfx12 architecture.

Translation units are compiled separately and linked, so per-kernel flags stay scoped: `-mcumode`
applies to `r4d_gdn_chunk_scan_k128_v128_c64_bf16` alone. `-ffp-contract=off` applies to every unit
because the quantised all-reduce requires it: otherwise the two ranks fuse different products and
diverge by about 1 ULP.

## Adding a kernel

1. Write the `.hip`; name the entry point for what it computes and the geometry it is compiled for.
2. Declare it in `r4d.h`, and add a `_dims()` accessor if it has compiled-in geometry a caller
   should be able to read.
3. Name the file after the entry point, geometry included. Only shared machinery that provides no
   kernel (`r4d_common.h`, `r4d_dt16.h`, `r4d_gdn_wmma.h`) is named for what it is.
4. Add the translation unit to `R4D_UNITS` in `libr4d/CMakeLists.txt`, with any per-unit flags.
5. Add a `RadKernelInfo` row in `libr4d/r4d_rows.cpp` whose launch is the
   `(const RadArgs*, RadStream)` entry beside the kernel. The selector reads only these rows, so a
   kernel without one cannot be resolved. Give it the `op` it implements (rows may share one) and
   write its geometry as constraints as well as prose.
6. Add a case to `libr4d/r4d_selftest.cpp` so the row is called at least once; a row without one
   reports `no smoke case`.

## Measuring W4 and BF16 decode GEMMs

`r4d_selftest <libr4d.so> --perfw4 N K M [iters]` sweeps configurations of the asymmetric
W4-weight/F16-activation kernel. `--perfw4bf16` has the same arguments but reads BF16 activations,
with the existing BF16-to-F16 conversion inside the GEMM, as HYV3's attention and dense MLP do at
decode. For example, `--perfw4bf16 4096 2048 1` measures its TP1 query projection. Activations are
initialized and weights rotate through more than 256 MiB, including at small shapes.

`--perfbf16 N K M [iters]` sweeps the plain BF16 skinny GEMMs. Its weights also rotate through
more than 256 MiB and at least two complete banks, without a copy-count cap that would leave small
shared-expert projections in cache. HYV3 TP1's shared gate/up and down are `1536 2048 1` and
`2048 768 1` respectively.

These are timing diagnostics, not correctness checks or whole-model throughput results; validate
candidate settings numerically and end to end before keeping them. Store machine-specific choices
in the normal rad-tune cache, not architecture-specific launch overrides. Neither dense sweep
measures the routed-expert `moe_gemm_q` kernel.

`r4d_selftest <libr4d.so> --perfhyv3moe M [iters]` measures HYV3's actual TP1
signed-I4 expert projections (gate/up 1536x2048, down 2048x768, top-8 of 128).
It rotates the actively addressed expert codes **and** scales through more than 256 MiB,
using identical copies behind pointer tables, and checks all output bytes against the
original decode form. Missing rows, failed launches and mismatching outputs fail the command.
This is a kernel timing/parity diagnostic, not a whole-model benchmark or an independent
numerical oracle; the `moe_gemm_w4a8` selftest supplies host-decoded numerical checks.

The older `--perfmoe` retains Flash-Next's asymmetric TP2 projection geometry even if a
different expert count/top-k is given. It repeatedly addresses the same experts; a large
allocation alone does not make its single-token measurements cold-weight measurements.
