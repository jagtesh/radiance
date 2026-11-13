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

## Live on Swift, 2026-11-13

The tree is the default for this plugin's DFlash2 drafter (`tree_pays`) and Swift's profiles run
`--draft-coupling off --draft-short-from 4`. Tested before and after the switch, on side instances:

- a 22-turn tool-calling session (two seeds) and four concurrent ones: clean, no engine warnings;
- several streams, sampled reasoning, total tokens/s for chain / tree with the short block from 2
  / tree always long: 2 streams 157 / 157 / 181, 4 streams 238 / 299 / 290, 8 streams
  337 / 460 / 346; from 3 and from 4 are within noise of each other at 3 and 4 streams, hence 4;
- long context (109k-token prompt, cached prefix reused): tree 48.1 ms a step and 98 tokens/s
  against the chain's 57.2 ms and 71, since the tree attention is the split-KV decode kernel
  where a 16-row chain takes the query-tiled one;
- per-op profile: the tree step's extra time was all in `gdn_recurrent_update_tree` (87 us a layer
  against the sequential 50). Taking k and q in separate passes, which the fixed anchor allows,
  brought a 16-row step from 35.3 to 34.1 ms: reasoning 122 tokens/s (chain 105), code 250 (239).

An independent read of the commits found no defect in the kernels or the path plumbing; its
hardening points are in: a decode step the tree pair cannot hold, or a tree step on a layer with
no tree attention, now fails the step instead of falling back to the chain forms; the delta-net
layers keep the sequential pair when the drafter ends up with a chain; `acc_npath` is cleared with
the drafter's other state.

Open: rejection sampling for sampled tree rounds (item 8), node count by measured cost (item 9),
lookup branches (item 11); the conv tree kernel reads its taps from memory (21.8 us against 18.2).

## The three remaining items, measured (2026-11-13)

Each was sized on Swift before building; none is built, for the reasons given.

**Item 9, node count by measured cost.** MegaCapybara needs it because a verify row is a large
share of its 11 ms step. Here a row is about 0.15 ms of a 34 ms step:

- one stream, reasoning at temperature 1: 15 nodes 4.18 tokens a step at 34.1 ms (122 tokens/s),
  7 nodes 3.60 at 31.7 ms (113). More nodes pay, up to the 16 rows the replay-factor layout holds.
- the engine's own acceptance- and cost-driven window (`--draft-window adaptive`) with trees, at 1,
  2, 4 and 8 streams: 105 / 201 / 293 / 508 tokens/s against the fixed tree's 106 / 200 / 307 / 509.
  With the faster recurrence the long block at 8 streams (498) is level with the short one too.

So the count stays fixed at `--num-speculative-tokens`, and the short block from four streams is
the only load rule.

**Item 8, rejection sampling for sampled rounds.** Its gain is what sampling the drafts from the
drafter's own law adds over agreement. On the chain, three seeds, temperature 1: agreement 3.58 /
3.53 / 3.44 tokens a step, the exact coupling 3.72 / 3.55 / 3.59, about 3% (MegaCapybara reports 4
to 6% for the same change on its chains). On a tree the siblings already hold the alternatives a
sampled draft would have covered, so the remainder is smaller still, for a sampled tree builder,
a per-node law on the wire, a new verify op and its binding. Agreement on the tree is exact and
has no law to get wrong.

**Item 11, lookup branches.** The existing prompt lookup ahead of a drafter (`--draft-ngram-first`)
is host-side and serialises commit, lookup and drafting; a tree is verified only behind a step
issued ahead, so the two cannot be combined (the engine refuses it). Lookup in a tree needs the
sequence's tokens and a matcher on the card, feeding `dflash_tree`. MegaCapybara measured +3% on
recorded real work and +8 to +26% on synthetic edits. Sized here offline, on what Swift generated
in two tool-calling sessions (its tokens against the conversation's, a copy counted after a 16- or
8-token match): a debugging session has 12 to 14% of its tokens in copy runs of 16 or more, an
edit-only one 42 to 50%. If every such run landed 16 tokens a step where the tree lands 8.7 on
code, that is 3 to 4% fewer steps on the debugging session and 8 to 14% on the edit-only one, an
upper bound, since the drafter already does better than 8.7 on text it can see. That matches
MegaCapybara's own numbers, for the largest piece to build. A tool call's arguments are JSON, so
file text copied into one is escaped and only matches the context between line breaks; most of
the long runs are the model repeating its own earlier arguments.

Also open: a tree of more than 15 nodes (the factor block holds 24 tokens; the tree kernel's
pair-weight scheme and the path width are sized for 16).

## N-gram lookup with the tree (2026-11-13)

`--draft-ngram-first` now runs with a tree drafter. The engine had refused the pair, but the
lookup path already runs the card's acceptance and compaction before the drafter; two things were
missing. The drafter's context rows after a tree verify were staged by the host as a chain, which
put the tree's rejected siblings into the drafter's cache (the target's output stayed exact, the
next proposals got worse: first-position acceptance 76% against 86%); they are now restaged from
the accepted path on the card whoever staged the verify. And a copy now goes to the verifier only
when it is expected to land more than the drafter has been landing on that request, with every
sixteenth losing lookup let through as a probe: a tree drafter that sees the same text lands
eleven or more tokens on it, and a copy into a tool call's JSON breaks at every escaped line end.

Swift, one stream, side instances, tokens/s (decode) over two seeds a workload:

| workload | exact chain | tree | tree + n-gram lookup |
|---|---|---|---|
| fresh code | 241 | 248 | 248 |
| prose story | 83 | 85 | 84 |
| reasoning, T 1.0 | 102 | 110 | 108 |
| refactor a whole file | 387 | 395 | 476 |
| verbatim quoting | 401 | 380 | 472 |
| JSON extraction | 237 | 267 | 270 |
| translation | 135 | 152 | 149 |
| tool session, edits | 304 | 318 | 328 |

Prose and reasoning land the same tokens a step with and without lookup (2.91 and 3.75); their
1 to 2% is the lookup mode staging each step from the host rather than ahead. A copied step lands
15.4 tokens and skips the drafter's query pass (32.5 ms a step against 34.7). Four and eight
streams: 306 and 487 tokens/s against the plain tree's 307 and 509. Proofreading and the
debugging session are left out: the runs generate different text (820 to 2,036 tokens for the
same proofreading prompt), so their rates are not comparable. Swift's profiles turn it on.
