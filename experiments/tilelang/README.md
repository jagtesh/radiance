# TileLang against libr4d on the R9700

Question (2026-11-24): does TileLang (https://github.com/tile-ai/tilelang, 0.1.15), which claims
to optimise a kernel for its target, reach the level of libr4d's hand-tuned RDNA4 kernels?

Each kernel was written three ways: **plain** (as TileLang's quickstart or its example writes it,
one configuration), **autotuned** (the same body over a grid, in the style of
`examples/gemm/example_gemm_autotune.py`), and libr4d's own (`r4d_selftest --perf*`).

## Results

Card idle apart from the two resident engines (busy 3 to 6%), bf16 throughout.

| kernel, shape | TileLang plain | TileLang autotuned | libr4d | autotuned vs libr4d |
|---|---|---|---|---|
| GEMM, M 1024 x N 4096 x K 4096 (prefill) | 445 us | 277 us | 325 us | TileLang 15% faster |
| the same, random operands | 457 us | 292 us | 336 us | TileLang 13% faster |
| GEMM, M 64 (skinny) | 103 us | 82.3 us | 77.6 us | libr4d 6% faster |
| GEMV, M 1 (decode; weight stream) | 78.6 us | 56.3 us (596 GB/s) | 66.4 us (505 GB/s) | TileLang 15% faster |
| dense attention, 1024 rows x 16 heads x 128 | 0.317 ms | 0.287 ms | 0.18 ms (`attn_dense`), 0.16 ms (`attn_prefix_self`) | libr4d 37 to 44% faster |
| rmsnorm, M 1 x 4096 (launch floor) | 6.2 us | 4.8 us | 6.15 us | TileLang 21% faster |
| rmsnorm, M 1024 x 4096 | 15.8 us | 15.1 us | 31.2 us | TileLang 2x |

Winning configurations: GEMM M 1024: 128 x 128 tiles, block_K 64, 128 threads, rasterisation on
(stages 0 to 3 within 1%). GEMM M 64: 64 x 64, block_K 64, 256 threads. GEMV: split-K, one wave
a row (`BLOCK_N` 1, 32 reduce threads). Attention: 64 x 32, 128 threads, one block a query tile.
The logs are in `results/`.

What the table does and does not say:

- **Plain TileLang is not at our level**: 20 to 40% behind on every WMMA kernel. Nothing is
  optimised for the card automatically; the gain is the grid search, which is cheap to write
  (a list of tile sizes) and slow to run (5 to 20 s a configuration, 30 min for 192).
- **Autotuned, it beats libr4d on three simple bf16 kernels** and loses on the M 64 GEMM and,
  clearly, on attention, where its RDNA path is limited (below).
- **Only bf16 and f16 can be compared.** On RDNA, `T.gemm` emits only the f16/bf16 WMMA: fp8,
  int8 and int4 operands fail at compile time (`Unsupported a_dtype`, in 0.1.15 and on main of
  2026-11-24). The fp8, int8, int4 and FP4 GEMMs that serve our models cannot be written with it.
- The timings differ in method in TileLang's disfavour: libr4d's are HIP events on the stream,
  TileLang's are wall clock over the same back-to-back launches through its Python call path.
- The libr4d GEMMs keep contracts TileLang's do not (byte identity between the skinny and tiled
  rows, row clamping for any M and N, shapes as runtime arguments). TileLang's kernels are
  compiled for one shape.
- rmsnorm at M 1024 re-reads one 8 MB buffer, so both sides are in cache; the figure compares the
  kernels' instruction work, not memory bandwidth.

Failures seen while tuning (reported as launch errors, not rejected at compile time): GEMM
256 x 256 tiles with block_K 32; attention 128 x 64 and 32 x 64 tiles; attention 16 x 16 with
64 threads (divide by zero in the compiler). TileLang's own AMD attention example documents that
RDNA is limited to 32 x 32 tiles and `k_pack` 1; 64 x 32 worked here and was the best.

## Carrying TileLang's choices into libr4d's kernel

`r4d_tiled_variants.hip` is `r4d_gemm_bf16_nt_tiled`'s non-split body, standalone, with the
choices of TileLang's best configuration as switches (M 1024 x N 4096 x K 4096; every variant's
output is bit-identical to the current kernel's):

| variant | time |
|---|---|
| libr4d's choices: 8 waves of 4 x 2 tiles, register prefetch, column stores | 324 us |
| + results through LDS, stored as 16-byte row chunks | 312 to 318 us |
| + TileLang's block order (panels of ten) | 324 us |
| + no register prefetch | 469 us |
| TileLang's block: 4 waves of 4 x 4 tiles, prefetch | 1069 us |
| the same, no prefetch, row-chunk stores, its block order | 673 us |

- libr4d already used TileLang's tile (128 x 128) and block_K (64); those had nothing to give.
- The row-chunk store is worth 2 to 4% and keeps the bits. It is the one change worth taking to
  the real kernel (not done: it needs the clamped edges handled).
- The 4 x 4 block does not transfer by copying the parameter: in our body it needs more than the
  192 VGPRs the compiler allows it and spills to scratch (56 to 328 bytes), where TileLang's
  generated code for the same block fits with none. The 44 us TileLang is ahead by is in how its
  code is laid out, not in a parameter we could set.

## Reproducing

    . ./env.sh                      # venv at /opt/tilelang/venv (13 GB, ROCm 10 torch), outside the tree
    $TLPY gemm_bf16.py 4096 4096 1024 [--tune] [--rand] [--cfg JSON]
    $TLPY gemv_bf16.py 4096 4096 [--tune]
    $TLPY attn_dense.py 1024 16 [--tune]
    $TLPY rmsnorm.py 1 4096 [--tune]
    r4d_selftest libr4d.so --perfbf16 4096 4096 1024 | --perfattn 1024 16 | --perfops 1 4096
    # r4d_tiled_variants: the build line is in its header; ./r4d_tiled_variants 4096 4096 1024 100 [rand]

Setup notes: `uv pip install tilelang`, then torch from `https://download.pytorch.org/whl/rocm10.0`;
TileLang finds the HIP runtime only as `libamdhip64.so`, so `/opt/tilelang/shim` holds that name
linked to torch's copy (one runtime in the process). Timings need the card to itself: run one
script at a time.

## What was carried into libr4d (2026-11-27)

Two of TileLang's wins went into libr4d, both byte-identical to the kernels they replace (checked
by `dual_rmsnorm.cpp` and `dual_gemm.cpp`, which load the old and new `libr4d.so` side by side, and
by the rows' self-test cases):

- **rmsnorm** (`r4d_model_bf16.hip`, `rmsnorm_wide_body`): the row read once in 16-byte loads into
  LDS, the sum of squares in the same `kR4dSumLanes` partition from LDS, 16-byte stores. 0.46-0.48x
  the time at 128 to 2048 rows of 4096-5120, 0.63x at one row of 5120 or 8192, 0.75-0.89x at 8 to 64
  rows. Taken from 256 columns up (128 lost); one shape loses, one row of exactly 4096 (4.77 against
  4.53 us). 1404 shape, alignment and gain combinations byte-identical; nine norm cases pass.
- **tiled bf16 GEMM** (`r4d_gemm_bf16_nt_tiled.hip`, `RSTORE`): the result through LDS and out as
  16-byte row chunks, where N is a multiple of 8 and C aligned. 0.963x at 1024 x 4096 x 4096,
  0.97-0.98x at 256-384 rows, unchanged (within 0.5%) elsewhere. 15 shapes byte-identical,
  including ragged M and N and split K; the four bf16 GEMM cases pass.

Not carried: the decode GEMV (596 against 505 GB/s). It is a scalar dot product with its own
reduction, so at M = 1 a token would round differently from the same token in a larger op, which
libr4d's bf16 GEMMs promise not to do (`bf16_band_edge`, the split rule in `r4d_gemm_args.h`). The
bit-compatible lever, more K splits, was already measured slower by `--perfbf16`.
