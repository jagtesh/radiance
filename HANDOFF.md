# Inkling 2 Mini on the R9700

**2026-11-21, 13:57 UTC · `main` at `365f5731`.** Radiance serves `radiance-inkling-2-mini` with native M2XFP4 weights and a seven-node DSpark tree. The manager reported both Inkling and Swift ready with zero requests in flight at the handoff check. Inkling’s live `/server_info` reported the `inkling2loop` architecture, the `inkling-dspark` block drafter, and host placement for the input embedding and vision tower. The greedy coding baseline with reasoning disabled reached **103.3 tok/s and 3.45 committed decode tokens per verification**. The working goals are six tokens per verification and over 150 sustained tok/s. [Serving configuration](radiance.conf) · [Live measurements and route receipt](experiments/inkling-kernels/r9700-live-tree.json)

On 2026-11-21, commit `60c6d52c` set Inkling’s default reasoning effort to `high` (0.9), matching the published template. The served temperature is 1.0. A managed chat request with both fields omitted rendered the same prompt as explicit high effort. On the coding fixture, the verified prefix-cache hit returned its first token in 135 ms and decoded 2,048 tokens at 81.4 tok/s (2.76 committed decode tokens per step). It reached the limit during reasoning. The short arithmetic control returned the correct answer and stopped naturally. [Default-settings benchmark](experiments/inkling-kernels/r9700-high-defaults.json)

## What runs today

- **Archive.** The native RAD2 container holds the looped target, vision encoder, tokenizer, and BF16 DSpark head. The conversion recipe quantizes routed experts and main attention projections to M2XFP4 and retains the vocabulary matrices and controllers at source precision. The manifest records 17,461,870,808 bytes and SHA-256 `b5262f9b5753346c390270862b1154a142783bbac91247615606e257495c4339`. The source directory currently contains only `config.json`. The served archive and benchmark receipts are local, untracked files. The converter, recipe, runtime, and test harnesses are in Git. [Archive manifest](models/inkling-2-mini/archive.json) · [Conversion instructions](models/inkling-2-mini/README.md) · [Quantization recipe](data/recipes/inkling-2-mini-m2xfp4.recipe)
- **Draft and verify.** DSpark consumes four target features and runs its trained eight-row block, one anchor and seven prediction positions. The GPU scores the vocabulary conditional on each parent’s recurrent state, keeps four children per expansion, and allocates the node budget to the highest-scoring available paths. The target verifies the tree in one pass. Each row attends only to its ancestors and uses its logical depth for relative attention. Following a partial match, the target convolution history, KV cache, and drafter conditioning carry forward the accepted path. A token commits when it matches the target’s pick at its parent. [DSpark graph](arch/inkling2loop/dspark.h) · [Tree proposer](libr4d/r4d_inkling_tree.cuh) · [Target kernels](libr4d/r4d_inkling.hip)
- **Serving profile.** One sequence, 16,384-token context, BF16 KV, and up to 256 batched tokens. Prompt lookup runs first and can propose a linear continuation of up to 15 tokens. A lookup miss runs the seven-node neural tree. The input embedding supports sparse reads from pinned host RAM, and the vision tower also lives in host RAM. This placement allowed the long-context request and image checks to complete beside resident Swift after earlier managed attempts exhausted VRAM during startup or KV growth. [Model configuration](radiance.conf) · [Placement implementation](core/place/planner.cpp)

## Performance and the choice of seven nodes

The managed measurements below used the same 11,516-token coding prompt, greedy decoding, and neural proposals with prompt lookup disabled for the request. Time to first token includes prompt processing. The uncached row used a running worker. The cached row reused 11,488 prompt tokens. [Managed sustained runs](experiments/inkling-kernels/r9700-live-tree.json)

| Prompt cache | Output tokens | Time to first token | Decode tok/s | Verifications | Committed decode tokens/verification |
|---|---:|---:|---:|---:|---:|
| Empty | 512 | 6.91 s | 100.9 | 151 | 3.38 |
| Prefix reused | 2,048 | 108 ms | 103.3 | 593 | 3.45 |

The width comparison used separate expert-tiered workers on the same R9700 and build, before the final host-placement change. Each warm result is one 512-token completion. Holding placement and prompts fixed makes these rows the comparison to use when choosing a tree width. The coding prompt had 11,516 input tokens and the reasoning prompt had 10,830. [Matched chain and tree measurements](experiments/inkling-kernels/r9700-live-tree.json)

| Proposal | Target rows | Coding tok/s | Coding tokens/verify | Reasoning tok/s | Reasoning tokens/verify |
|---|---:|---:|---:|---:|---:|
| Seven-token chain | 8 | 73.8 | 3.10 | 63.9 | 2.68 |
| Seven-node tree | 8 | **78.9** | 3.38 | **72.5** | 2.82 |
| Eleven-node tree | 12 | 77.2 | 3.93 | 65.9 | 3.04 |
| Fifteen-node tree | 16 | 73.4 | **4.06** | 55.9 | 2.82 |

Seven nodes won on elapsed decode time for both workloads. Fifteen nodes bought another 0.68 coding tokens per verification over seven, but the extra work per pass cost more time than those tokens saved. Swift’s earlier 186.4 tok/s coding run provides a reference point for the remaining gap. Its DFlash2 drafter delivered 6.65 output tokens per decode step over 2,048 tokens. [Swift run counters](experiments/inkling-kernels/r9700-sustained.json)

## Correctness evidence and open work

- Two 192-token live traces took 19 lower-ranked children across the coding and arithmetic prompts. Fresh target-only replay reproduced the next token at all ten sampled branch prefixes. At five off-branch coding prefixes, clean DSpark replay reproduced the top token and all seven proposed paths. Full-vocabulary scores differed by 1.46–3.02% in relative L2. The scalar kernel tests also cover sibling masking, depth-relative attention, and convolution history across successive partial rejections. [Branch and replay evidence](experiments/inkling-kernels/r9700-live-tree.json) · [Kernel regression tests](tests/r4d_emu/test_inkling.cpp)
- Managed greedy and sampled arithmetic both returned the twelve requested squares and stopped naturally. Red and blue image checks and a required weather tool call for Oslo passed. A separate prompt-lookup control copied identical 192-token ledger spans cold and with prefix reuse, using zero neural proposal rows. [Quality and lookup receipts](experiments/inkling-kernels/r9700-live-tree.json)
- **The first unresolved accuracy question is the long greedy divergence.** Chain and tree produced different continuations after a shared prefix on both long prompts. Those runs ended at their token budgets. The 2,048-token managed run had 12 duplicate 16-grams. That count alone cannot establish answer quality or diagnose a loop. The next diagnostic is to capture target logits at the first divergent token on the identical prefix, compare its top-two margin across target-only, chain, and tree verification, then check cache and convolution state if the winner changes. Follow with natural-stop coding tests that execute the generated solution. [Live receipt](experiments/inkling-kernels/r9700-live-tree.json) · [Capture and clean-replay harness](experiments/inkling-kernels/capture_tree.py)
- **The next speed experiment is to time the wider pass by component.** Measure proposal-head time, target verification, and accepted-path compaction for 8, 12, and 16 target rows at matched context lengths. Use tokens per verification and elapsed decode time together. Keep prompt lookup disabled for that comparison, and report lookup-selected rows separately on edit or copy workloads. [Proposal benchmark](experiments/inkling-kernels/tree_bench.hip) · [Earlier replay study](experiments/inkling-kernels/tree-replay.md)

## Commits and reproduction

| Commit | Change |
|---|---|
| `395f6ab7` | Native Inkling decoder, vision support, quantization recipe, and R9700 kernel work |
| `7b008bf5` | Integrated DSpark head and independent prompt-lookup width |
| `6e81f25b` | Standalone GPU tree proposal and recorded-anchor replay harness |
| `0bc92e01` | Live tree proposal, target verification, accepted-path state handling, and seven-node serving default |
| `365f5731` | Sparse anchor embedding placement, placement regression test, and vision placement for managed co-residency |

From the repository root, the following commands exercise the focused host tests and a managed inference smoke test. The last command uses a lighthouse workload and checks that the worker accepts drafts. The tables above use the coding and scheduling prompts. [Managed test driver](experiments/inkling-kernels/serve.py) · [Benchmark prompt fixtures](results/ngram-first/decode-profiles/confirm-df16/measurements/prompts.json)

```sh
ctest --test-dir build --output-on-failure -R '^(arch_test|place_test|advance_test|sched_test|r4d_emu_inkling)$'
flock /tmp/radiance-gpu-experiments.lock python3 experiments/inkling-kernels/serve.py --require-draft
```

For branch tracing, run `capture_tree.py OUTPUT --suite short --tree-nodes 7 --check-replay` under the same lock, using a fresh output directory on disk. It launches the canonical engine on a private port and writes per-step GPU dumps. Allow VRAM for that additional worker before starting it. The previous run’s 73 MiB scratch directory was removed from the RAM-backed `/tmp`. Production uses `build/bin/radiance-manager` and `build/bin/radiance`. For future source changes, use the repository’s full-tree build and rolling deployment procedure. [Capture harness](experiments/inkling-kernels/capture_tree.py) · [Build and deployment instructions](AGENTS.md)
