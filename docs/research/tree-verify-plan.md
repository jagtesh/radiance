# Tree verification for Swift, the MegaCapybara way: what to build

Source analyses: `megacapybara-tree.md` (how MegaCapybara 1.38 does it, from its binary) and
`megacapybara-drafter.md` (its drafter against ours). Decision (2026-11-13): match its approach
all the way, exact output only.

What MegaCapybara does, mapped onto this tree:

| # | MegaCapybara | Here | State |
|---|---|---|---|
| 1 | Best-first tree from the drafter's pair scores, up to 15 nodes, depth 7 | `dflash_tree` (libr4d), `rad_drafter_tree` | exists (Gemma 4); not wired for Qwen |
| 2 | Tree attention: K/V at position + row, rotary at position + depth, ancestor mask | `attn_paged_qrow_tree`, `RadBatch::spec_parent` | exists |
| 3 | KV compaction of the accepted path | `ADV_COMPACT` / `Engine::tree_compact` | exists |
| 4 | DeltaNet verify with the stored state untouched, ancestors-only corrections, per-row records | `gdn_recurrent_update_tree` | host reference done; libr4d kernel to write |
| 5 | Conv taps through parent hops, ring update at commit | `gdn_conv_update_tree` (and the fused form) | host reference done; libr4d kernel to write |
| 6 | Commit: replay the kept rows in path order from the records | the anchor replay, by `spec_path` | host reference done; needs `RadBatch::spec_path` filled by `ADV_TRUNK` from `StepSlot::path` |
| 7 | Greedy acceptance: follow the child equal to the row's argmax | `accept_tree` | exists |
| 8 | Sampled acceptance: children drawn without replacement (Gumbel) at 0.9 T, recursive rejection sampling | to write; until then sampled rows use agreement on the tree, which is also exact | not started |
| 9 | Node count per round by expected tokens per measured ms | to write | not started |
| 10 | Drafter block of 7 (trained length) | Swift drafts 15 on a chain | to change with the tree |
| 11 | Lookup branches merged into the pair scores, a chain tail past them | prompt lookup exists as a chain drafter | not started |
| 12 | Loop guard gating sampled trees | `--loop-guard` | exists |

Order of work: (4)(5) in libr4d against the host reference, (6) the batch field and the card's
advance, the Qwen plugin's wiring (tree ops, `rad_drafter_tree`, `attn_paged_qrow_tree`,
`tree_pays` behind a switch), then measure against the chain; then (10), (9), (8), (11).

How the recurrent tree kernel works (item 4). The step's anchor state S0 stays in registers and is
never updated in the token loop. With G_r the product of the decays along row r's root path
(itself included) and D(j, r) the product over the path nodes after j down to r:

    S_r k_r (decayed parent state) = G_r (S0 k_r) + sum over ancestors j of D(j, r) (k_j . k_r) u_j
    u_r = beta_r (v_r - that)
    o_r = G_r (S0 q_r) + sum over ancestors j of D(j, r) (k_j . q_r) u_j + (k_r . q_r) u_r

The pair dots k_j . k_r and k_j . q_r are per key head and go to LDS once a workgroup; u_j is one
float a row a thread keeps. A chain is the tree whose every parent is the row before, so the tree
kernel on a chain must agree with the sequential kernel to rounding, and with the host reference
on a tree.

## State on 2026-11-13

Built and committed: the host reference and the GPU kernels for items 4 to 6, `RadBatch::spec_path`
and the card's advance, tree attention at Swift's 6 queries a KV head (the gqa-2 tree kernel at
three query groups a head), the Qwen plugin's wiring, and `--draft-tree on`.

First end-to-end run (Swift, one stream, greedy, a 400-token reasoning prompt, side instance with
`--draft-coupling off`): the drafter runs its trained block of 8 and proposes 15-node trees.

| | tokens a step | ms a step | tokens/s |
|---|---|---|---|
| chain of 15 | 3.96 to 4.00 | 33.4 to 33.6 | 116 to 118 |
| chain of 7 | 3.64 | 31.3 | 114.5 |
| tree of 15 nodes | 4.35 to 4.40 | 35.3 to 35.6 | 121 to 122 |

Correctness check: per-token log-probabilities of the tree run against the chain-of-15 run agree as
closely as chain-of-7 agrees with chain-of-15 (mean absolute difference 0.0133 against 0.0130,
maximum 0.17 against 0.18; this engine's logits depend a little on the step's shape), and the
texts part at a near-tie (log-probabilities -0.89 and -0.99) after 226 tokens, later than the two
chains part (136).

Next: the same on sampled reasoning and on code; the tree step's extra 1.9 ms (the attention reads
each KV head three times, and the tree pair is unfused and unchained); node count by measured cost
(item 9); sampled rounds by rejection sampling (item 8); lookup branches (item 11).

Sampled and code, same day (Swift, one stream, side instance; the chain is today's exact coupled
chain of 15, the trees use agreement on the target's own draw, which is also exact):

| | code, T 0.7 / top_p 0.8 | reasoning, T 1.0 |
|---|---|---|
| exact chain of 15 | 8.20 tokens a step, 239 tok/s | 3.55, 105 tok/s |
| tree of 15 over the trained block of 8 (MegaCapybara's shape) | 6.85, 191 tok/s | 3.83, 108 tok/s |
| tree of 15 over the 16-row block | 8.70, 240 tok/s | 4.18, 117 tok/s |

A tree step costs 35.3 to 35.9 ms against the chain's 33.6 to 33.9. The plugin's tree therefore
keeps the deployment's block (`RADIANCE_DFLASH_TREE_BLOCK=8` selects MegaCapybara's). Not yet run:
several streams (the short block's 3-node tree), long contexts (the tree attention reads each KV
head three times), tool calls with a grammar, prefix-cache resume. Swift's profiles stay on the
chain until those are.
