# Inkling 2 Mini on gfx1201

On the native M2XFP4 manager route, warm decode rose from **9.08 to 59.37 tokens/s**. The table uses the same prompt and sampling parameters before and after the change.

| Workload | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Cold prefill, 4,998 input tokens | 359 tokens/s | 1,963 tokens/s | 5.47× |
| Warm decode, 512 output tokens per request | 9.08 tokens/s | 59.37 tokens/s | 6.54× |
| Cold end-to-end, 4,998 input and 512 output tokens | 70.07 s | 11.18 s | 6.27× |

The cold figures use one request per build. The warm figures average two requests per build, each with 4,976 cached tokens. A second 4,998-token prompt populated a fresh prefix entirely on the new worker. Its two warm repeats delivered 59.31 and 59.26 tokens/s and reproduced its cold output exactly.

At 4,998 keys, full attention improved 32.0× for one query and 9.7× for 256 queries. The routed gate/up and down projections improved 15.3× and 13.2× at decode, and 8.9× and 7.1× at 256-token prefill. Routed outputs matched the original BF16 values bit for bit in every comparison. Across the attention fixtures, the largest relative L2 difference was 0.000205. The changed attention summation order affects rounding, and the original 512-token greedy stress response changed. All 16 single-token probes retained their top choice. Natural-stop checks passed for arithmetic, both image colors, a required tool call and its result, and a 13,788-token recall prompt. [Kernel A/B measurements](r9700-kernels.csv) · [Production kernel timings](r9700-production.csv) · [Serving measurements and parity probes](r9700-serving.json)

## Reproduce the measurements

The GPU benchmark calls the same HIP launch functions as the native Radiance worker. It uses the 24 query heads, eight KV heads, 1,024-key local window, and both routed expert projections from the model. It measures the active plugin from a full Radiance build. The native archive is required only for the serving benchmark.

Run these commands from the repository root on the R9700 host.

```sh
rocm_root=/opt/rocm/core-10.0
"$rocm_root/bin/hipcc" --offload-arch=gfx1201 -O2 -Iabi \
    experiments/inkling-kernels/bench.cpp -x none build/radiance_home/kernels/libr4d.so \
    -Wl,-rpath,"$PWD/build/radiance_home/kernels" -Wl,-rpath,"$rocm_root/lib" \
    -o /tmp/inkling-kernel-bench
flock /tmp/radiance-gpu-experiments.lock /tmp/inkling-kernel-bench
flock /tmp/radiance-gpu-experiments.lock python3 experiments/inkling-kernels/serve.py
```

Each kernel sample is the median of five HIP-event intervals over device-resident synthetic data. Each interval includes two or ten launches after a warm-up. The CSV's `case` column gives KV length for attention, K for expert projections, head dimension for clipping, depth for mixing, and the dynamic-tap flag for convolution. The balanced expert fixture distributes slots across 128 experts. The skewed fixture sends every token to the same eight experts through device pointer tables. Cache residency, expert imbalance, and launch overhead in a real request affect the end-to-end result.

The serving benchmark emits JSONL with prefix hits, model-reported timing, completion length, and an output hash. It sends the same 4,998-token prompt with greedy sampling for a cold request, a prefix-cache priming request, and two warm measurements. The benchmark uses the manager's configured credentials.

The attention prefill kernel uses the RDNA4 wave32 result layout to feed the probabilities into the value product. The independent correctness checks are `r4d_emu_inkling` and `r4d_emu_moemx`. [AMD RDNA4 WMMA guide](https://gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-1/)

## DSpark speculative decode on the R9700

Inkling's production profile uses the released BF16 DSpark head in the native M2XFP4 archive. Prompt lookup can propose fifteen tokens. A lookup miss runs the trained eight-row neural block, consisting of one anchor and seven proposals. The verifier and convolution histories accommodate either length.

| Workload | Prompt tokens | Prefix reused | Cold TTFT | Warm TTFT | Warm output tokens/s |
|---|---:|---:|---:|---:|---:|
| List generation, greedy | 4,997 | 4,976 | 2.58 s | 61–64 ms | 87.7–87.8 |
| List generation, temperature 1 | 4,997 | 4,976 | 2.53 s | 62 ms | 65.3 |
| Verbatim ledger copy, greedy | 3,908 | 3,888 | 2.00 s | 54–56 ms | 437–439 |

Each request produced 512 tokens on a resident worker. TTFT is the engine's time to its first generated token and includes reasoning. Each reported trial passed the pretrial GPU-idle check and a concurrent poll of other managed workers. On the greedy list, 15 neural proposals yielded 55.3–55.4 tokens/s, seven yielded 81.5–88.8, and target-only decode yielded 59.4. At 4,998 keys, global target attention took 91.4 µs for eight rows and 92.7 µs for sixteen. The neural recurrent vocabulary head took 1.47 ms for seven proposals and 3.14 ms for fifteen. On the copy workload the combined profile accepted every one of its 1,916 lookup proposals across four requests and reproduced the ledger exactly.

Run the serving benchmark against the selected manager with the following commands. To compare neural widths, set the Inkling section's speculative count to 7 or 15 and disable prompt lookup. The target-only control uses zero speculative tokens.

```sh
python3 experiments/inkling-kernels/serve.py --lighthouse Cobalt --require-draft
python3 experiments/inkling-kernels/serve.py --lighthouse Cobalt --temperature 1 --require-draft
python3 experiments/inkling-kernels/serve.py --workload copy --require-draft
```

The raw measurements include all profiles, prefix hits, GPU kernel timings, lookup counters, answer checks and the first greedy divergence from single-row decoding. [DSpark measurements](r9700-dspark.json)
