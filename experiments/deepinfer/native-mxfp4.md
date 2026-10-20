# Real-weight MXFP4 fusion prototype

`RADIANCE_EXP_MXFP4_GATED=1` enables an experimental architecture path, off by default. It replaces `gemm_nt_q` gate/up plus `gated_quant_fp8` with one paired MXFP4/SwiGLU/FP8 kernel, then runs the existing down projection. It does not alter the checkpoint, the snapshot cache, concurrency, headroom or other server defaults.

The initial exact scope is TP1/C1, M<=8, group32 MXFP4 gate and down weights, no BF16 consumer of the gated product, N divisible by256, 6144<=N<=36864, K divisible by128 and K<8192. Here N is twice the FFN width. These restrictions preserve the original gate/up decoder's unsplit-K configuration. Larger M and other weight formats use the existing path. The rebuilt architecture requires the rebuilt kernel plugin when enabling the flag.

The kernel keeps the original `decode1` FP8-WMMA K order and activation-scale carry. Each CTA computes both gate/up halves for the same128 FFN channels, retains their BF16 intermediate in LDS, computes the BF16-rounded SwiGLU product, and uses the existing wave32/group128 FP8 packing contract. It avoids the global gate/up intermediate and activation launch. Computing the two halves serially per CTA halves the grid compared with the unfused gate/up GEMM, which can hurt bandwidth/occupancy; performance is an experiment, not an assumption.

## Native real-weight fixture

Build `rad-native-mxfp4` centrally, then run with GPU/service coordination:

```sh
build-deepinfer/bin/rad-native-mxfp4 \
  build-deepinfer/radiance_home/kernels/libr4d.so \
  models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad 4 20
```

Arguments are plugin, actual model, consecutive real layer count (default4), and tape replay count (default20). The fixture reads `blk.L.ffn_gate_up.weight` and `blk.L.ffn_down.weight` directly from the container and uses the existing MXFP4 layout/relayout hooks to obtain the same fragment-order codes, transposed E8M0 exponents and reference exponents used by production. These names exist in the current container's string table. Weight bytes and matrix shapes are saved in metadata.

For M=1,2,4,8, three synthetic BF16 activation patterns (ordinary, zero, scaled) go through the real `quant_act_fp8`. Every real layer is checked for byte-identical gated FP8 codes/scales and final BF16 down-projection output against the existing gate/up+gated-quant+down chain. A mismatch or device error fails the executable. These are real model weights with synthetic activations; they are not captured model hidden states.

The fixture then measures native AQL tapes, round-robin across real layers, for both gate/up-through-quant and gate/up-through-down. It uses the actual existing MXFP4 GEMM for the baseline and down projection, including down's scratch/split-K behavior. The shared input quantization is precomputed outside timed regions. No ordinary HIP host-loop timing is used. No full-model token/s inference is inferred from these component results. Use three independent repeats and retain raw JSONL, binary/plugin hashes and invocation metadata.

## Serving validation after fixture passes

Keep snapshot cache enabled and `--max-num-seqs 1 --gpu-headroom-mib 11264 --max-model-len 114656`. Run opt-in full-model comparisons against the identical build with only the fusion flag changed. Include M=1 and seven-token draft verification (M=8), cold/warm prefixes and fixed output budgets. Require exact seeded output token parity and successful fallback at large prefill M. Save a separate per-op profile showing actual `gemm_mxfp4a8_gated` issue counts, then compare unprofiled ABBA throughput/TTFT; profiling adds synchronization and cannot establish end-to-end gains. Do not deploy an adverse or correctness-failing prototype.

## Offline report

After the centrally coordinated runs, create the derived report without GPU or service access:

```sh
python3 experiments/deepinfer/mxfp4_report.py \
  --native experiments/deepinfer/results/native-next \
  --serving experiments/deepinfer/results/mxfp4 \
  --out experiments/deepinfer/results/mxfp4-analysis
```

The native directory supplies `mxfp4-0.jsonl`, `mxfp4-1.jsonl`, and `mxfp4-2.jsonl`. Every repeat must include M1/2/4/8 × four real layers × three activation patterns: 48 byte-parity combinations, 144 across three repeats. Both native scopes retain raw baseline/fused times and report latency changes without assuming a win.

Serving comparisons exclude diagnostic/profile cases, aggregate unprofiled token totals over summed case wall time, and compare exact token IDs plus prompt hashes at equal request indices in the ABBA pairs. They separately preserve failed/incomplete cases and actual fused-op profile dispatch counts. Missing data remains pending. `measurements.json` and `README.md` are derived artifacts; raw JSONL, server logs and case metadata remain authoritative. The snapshot cache is now always enabled, so the serving matrix no longer uses its obsolete environment toggle.

## Fixture-only row-subtile/cache-hint sweep

The initial real-weight measurements passed all144 default-prototype parity combinations and showed only approximately0.6% M8 full-chain improvement, with M1 neutral. This does not establish an end-to-end model gain. An additional opt-in fixture sweep tests whether the paired kernel's smaller grid/LDS occupancy limits it:

```sh
build-deepinfer/bin/rad-native-mxfp4 \
  build-deepinfer/radiance_home/kernels/libr4d.so \
  models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad 4 20 --sweep
```

The sweep retains `baseline` and default `fused` (row_tile8, nt1), and adds `fused_r8_nt0`, `fused_r4_nt1`, `fused_r4_nt0`, `fused_r2_nt1`, `fused_r2_nt0`. Optional op parameters are passed by this fixture only; the architecture still omits them and retains row_tile8/nt1.

Each row subtile uses the same unsplit-K arithmetic on independent rows. M8 subtiles4/2 raise the grid from136 to272/544 CTAs, with adjacent row groups consuming the same weight tile. They also reduce gated-result LDS from4096B to2048/1024B. Whether improved occupancy/cache reuse offsets duplicated weight loads and WMMA work is unknown. `nt0` uses ordinary cached weight loads; `nt1` retains the initial non-temporal hint.

Every variant must pass48 real-layer/shape/pattern comparisons,288 per complete sweep repeat. Correctness JSON rows now carry `mode`, `row_tile` and `nt`; timing rows preserve these identifiers. Default invocations without `--sweep` retain their original four correctness rows and baseline/fused timing modes. Judge the sweep by full `gate_up_through_down` timings over the same real round-robin weights, with three raw repeats. No rowtile choice is promoted to model serving by this sweep.

Sweep repeats must vary timing order to reduce fixed-order clock/cache bias. Set `RADIANCE_MXFP4_FIXTURE_ORDER=0`, `1`, then `2` for the three independently launched repeats: normal order, reversed order (baseline last), and half-rotated order (baseline in the middle). Each M/scope always includes its own baseline and every selected fused variant. The fixture writes `fixture_order`, `variant_count`, and a `timing_order` record with the exact mode sequence. This is fixture-only control and changes no serving configuration. Baseline timing uses the original decoder's planner; the row_tile/nt selector fields apply to fused variants only.

The offline `mxfp4_report.py` now accepts either the original two-mode files or complete seven-mode sweep files named `mxfp4-0.jsonl` through `mxfp4-2.jsonl` under `--native`. Sweep reports require48 correctness combinations for each of six variants per repeat (288,864 total), retain each paired timing change and fixture order, and display every mode's full-through-down results. `all_three_fixture_orders_present` shows whether the repeats actually used0/1/2. Use a separate native input directory for the sweep so the initial experiment's raw data remains intact.

Serving metadata regression: the fixture now exposes each weight with its declared logical shape and stored dtype, matching `Ctx::bind_weights`, rather than the relayout output shape. The reference exponent allocation contains N bytes while its logical shape remains [N,K/32]. The fused parameters keep band M=8 for every actual activation M=1/2/4/8, reproducing ranged model dispatch. Previous native parity results used stored reference metadata and did not cover this serving ABI seam; rerun the corrected fixture before trusting serving selection.

Shared-input dual-accumulator research variant: `rad-native-mxfp4 PLUGIN MODEL 4 20 --dual` runs baseline, original fused (`dual=0`) and `fused_dual` (`dual=1`). `RADIANCE_MXFP4_FIXTURE_ORDER=0/1/2` changes their timing order as before. This is mutually exclusive with `--sweep`. Use layer count64 to exercise the complete target-layer weight footprint; count4 remains a cheaper first parity/selection pilot. Each fused mode must pass byte equality for FP8 codes, F32 scales and BF16 down outputs across every selected layer, M1/2/4/8 and three activation patterns. With four layers the dual fixture compares96 combinations/repeat; with64 layers it compares1536. Weight metadata matches production and the fused parameter M remains band8.

`dual=1` keeps independent gate/up WMMA accumulators while sharing one input slab and its scale-boundary data. It reuses one weight LDS tile, prefetching the next gate/up slab in registers while the current slab executes; it does not double weight LDS. Both accumulators retain their original K/WMMA and scale-carry sequence. The epilogue preserves gate/up BF16 rounding, SiLU-product BF16 rounding, wave32 quant reduction and q8 packing. Added accumulator/register pressure, weight-reference reloads and altered scheduling can still outweigh saved activation loads. This mode remains experimental and is not selected by the architecture by default; a component result alone is insufficient to promote it.

The `--dual` mode now tests every M1..8 (other fixture modes retain M1/2/4/8). Add `--include-draft` to append five actual `dflash.blk.L.ffn_gate_up.weight` / `ffn_down.weight` pairs. Requested draft pairs must exist and have the same served geometry, or the fixture fails explicitly. The `layer_ids` JSON record lists exact loaded gate weight names and target/draft counts. With four target layers the dual mode checks192 parity combinations/repeat; with64 target layers3072, and with64 targets plus five draft layers3312. Draft layers use real weights but synthetic activations; serving token parity remains necessary for convolution/residual semantics.

Baseline-policy correction: target layers retain `gemm_nt_q -> gated_quant_fp8`, while appended draft layers now run the actual `gemm_nt_q -> silu_mul_bf16 -> quant_act_fp8` chain using a real BF16 temporary. The SiLU implementation computes `(g/(1+exp(-g)))*u` in F32 then rounds the product once to BF16, matching the fused path. Metadata records `baseline_policy=target_gemm_gated_quant__draft_gemm_silu_mul_quant_act`; timing records retain actual native tape packet counts. Reports reject earlier pilot data lacking this policy as a faithful expanded baseline, though its component parity results remain informative.
