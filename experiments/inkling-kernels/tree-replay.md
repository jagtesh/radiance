# RDNA4 DSpark tree proposal replay

The seven-node HIP proposer covers **3.34 tokens per recorded coding step** and **2.99 per reasoning step**, including the target bonus or correction. The production chain covers 3.14 and 2.66 at those same anchors. Both would send eight rows to the target. Their measured proposal-head times are 1.43 ms for the tree and 1.41 ms for the chain. Radiance currently serves the chain. [Per-round GPU outputs and timings](r9700-tree.json)

| Long prompt | Input tokens | Complete anchors | Chain | 7-node tree | 11-node tree | 15-node tree |
|---|---:|---:|---:|---:|---:|---:|
| Async bounded cache | 11,516 | 162 | 3.14 | 3.34 | 3.65 | 3.85 |
| Resource-constrained scheduling | 10,830 | 190 | 2.66 | 2.99 | 3.26 | 3.44 |

The GPU expands the highest-probability available branch. It advances Inkling's recurrent state from that branch's actual preceding token, scores the full vocabulary, keeps the best four children, and normalizes over those four. The budget sets how many nodes it emits across its seven prediction depths. A temperature sweep over 0.5, 0.75, 1, 1.5 and 2 selected 2 on four separate short prompts, using equal weight per prompt and seven nodes. Temperature affects branch allocation only. The target continuation came from exact greedy verification. The implementation draws on best-first speculative tree search. [HIP implementation](tree_bench.hip) · [EAGLE-2](https://aclanthology.org/2024.emnlp-main.422/)

Each long request produced 512 tokens. At every included anchor the next target verification input matched the recorded anchor and all seven GPU proposals. Independent CPU and GPU implementations selected identical sets of token paths at all three budgets on all 352 long anchors. Two 15-node trees differed in insertion order. The long outputs had zero duplicate 16-grams. The requests stopped at the token limit during reasoning, so the study gives no completed-answer quality score. On the short cache prompt the output started repeating the opening code. Its 15-node result at temperature 1 reached 6.02 tokens per recorded step. [CPU replay](replay_tree.py) · [Outputs and ranks](r9700-tree.json)

A separate width control copied a known 512-token ledger prefix. All 18 requests produced identical token IDs, used CPU prompt lookup for every proposal, and reused 3,888 prompt tokens. Median engine decode-step time was 31.17 ms for eight rows, 36.14 ms for twelve, and 39.07 ms for sixteen on the expert-tiered worker. This measures ordinary linear verification on a copy task. A live Inkling tree still needs target attention with ancestor masking and depth-correct relative bias, convolution history from the accepted path, and accepted-path conditioning updates. Both those costs and the different anchors a live tree reaches matter to end-to-end tokens/s. [Width controls](r9700-tree.json)

## Reproducing the replay

Run from the repository root on the R9700 host. The capture starts the canonical engine on a private port and exits it after the requests. The isolated benchmark reads the original RAD archive and links the production chain implementation from the current build. Use a scratch filesystem with several GiB free for the intermediate FP32 logits.

```sh
study=experiments/inkling-kernels
scratch_dir=$(mktemp -d)
rocm=/opt/rocm/core-10.0
"$rocm/bin/hipcc" --offload-arch=gfx1201 -O3 -ffp-contract=off -std=c++17 \
    -Ilibr4d -Iabi "$study/tree_bench.hip" -x none build/radiance_home/kernels/libr4d.so \
    -Wl,-rpath,"$PWD/build/radiance_home/kernels" -Wl,-rpath,"$rocm/lib" \
    -o "$scratch_dir/tree-bench"
flock /tmp/radiance-gpu-experiments.lock python3 "$study/capture_tree.py" "$scratch_dir/long" --suite long
flock /tmp/radiance-gpu-experiments.lock env OPENBLAS_NUM_THREADS=4 \
    python3 "$study/replay_tree.py" "$scratch_dir/long" code-cache reason-schedule \
    --model models/inkling-2-mini/inkling-2-mini-m2xfp4.rad \
    --gpu-bench "$scratch_dir/tree-bench" --proposal-temperature 2 --output "$scratch_dir/long.json"
```

The short capture uses `--suite short` and workload names `cache-code probability toposort-code modular`. The independent verification-width control uses `--suite widths` and writes `widths.json` to its capture directory. The replay timings exclude file I/O, device uploads, the draft backbone, and target verification.
