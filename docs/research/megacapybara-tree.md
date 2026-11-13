# MegaCapybara 1.38: draft trees / draft forest for Qwen3.8-27B (static analysis)

Method: static reading only. Nothing was executed. Tags: **READ** = read from instructions, constants or changelog
text; **INF** = inference.

Detailed working notes (same folder as this file, `/tmp/claude-0/-opt-radiance/a9d7bc99-e1d4-4707-a37f-bc852ee595ab/scratchpad/mc/`):
- `notes_A_deltanet.md`: DeltaNet verify / commit kernels (PTX line references).
- `notes_B_tree_attn.md`: tree builder, selector, attention, KV compaction, penalties (PTX line references).
- `notes_C_engine.md`: Engine scheduler: dispatch, sizing, forest, lookup (x86 addresses).
- `notes_D_sampler_decoder.md`: Sampler::rrs / block_verify, Decoder host plumbing, parameter block (x86 addresses).

## 0. Material correction (matters for everything below)

The earlier `ptx-000..014.ptx` set is incomplete: it only holds the modules whose cubins carry debug PTX text, and
it does **not** contain `decode_ops.cu` (build_draft_tree_kernel, deltanet_verify*, deltanet_commit, attn_combine,
kv_compact) or `attn_prefill.cu` (attn_verify*). The binary's `.nv_fatbin` section (file offset 0x690130, size
0x24013a8) has 22 modules, each with a zstd-compressed PTX entry. They were decompressed statically to
`fat/m00.ptx` .. `fat/m21.ptx`.

| module | content |
|---|---|
| m12 | 27B `decode_ops.cu`, 107 kernels, index in `fat/m12.idx` |
| m18 | 27B `attn_prefill.cu` (attn_verify_kernel, attn_verify_mx_kernel, kv_dequant) |
| m19 | 27B deltanet prefill |
| m16 | 27B DFlash drafter (selector_walk / selector_pairs) |
| m13 | megakernel |
| m14 | sample.cu |
| m15 | mx_gemv.cu |
| m06-m09 | the same sources built for the 35B (namespace m35) |
| m03-m05, m10 | Flash-Next |

Scope note: many changelog lines about combs, "rank-c update", "PLE conv" and `MEGACAPYBARA_FLASH_*` describe the
**Flash-Next** decoder, not the 27B. Where the 27B code differs from the changelog wording, this report follows the code.

## 1. Tree construction

### 1.1 Drafter outputs (READ, m16 + host)
- `selector_pairs_kernel` (m16 lines 32-292) produces pair scores `float[7][16][16]` per conversation (0x1c00 bytes):
  `score[level][parent_cand][child_cand] = base[level][child] + sum_{t<256} gate[level][t] * A[parent_tok][t] * B[child_tok][t]`.
  Level 0 has a single row (the parent is the last committed token).
- Candidate tokens are `int[7][16]` (0x1c0 bytes): one list of 16 tokens per level, shared by all parents. Only the
  scores depend on the parent.
- `selector_walk_kernel` (m16 9471-10711), `WalkParams = {f32 T, f32 top_p, u64 seed, i32 skip}`: walks 7 positions,
  each scored with the same formula conditioned on the token actually picked at the previous position. This is the
  changelog's "the chain follows each node's best child under its parent" (CHANGELOG 41-42). T=0: argmax and a
  one-hot q. T>0: sample from softmax(score/T) with top_p. Outputs: chain tokens, `q[7][16]`, candidate ids,
  confidence (softmax at T=1 of the pick; changelog 1516 "confidence per draft").
- Host accessors: `Drafter::tree_rows()` = 7, `max_drafts()` = 7, `supports_trees()` = 1,
  `tree_scores_by_parent()` = 1, `trees_chain_only()` = 0 (only the Flash drafters return 1).

### 1.2 GPU builder: `build_draft_tree_kernel` (m12 20083-21232) (READ)
One warp, one sequence. Arguments `(scores, cand_tok, n, step_tokens, table, host_out)`; n = number of draft nodes
(1..15), step rows = n+1.
```
node 0 = anchor row (last committed token): depth -1 level, anc = 1
childp[0][c] = softmax16(scale * scores[level0][c])
for k = 1..n:
    (best, idx) = argmax over childp[0..k-1][0..15]     # ties -> lower index; stop if best <= 0
    p = idx >> 4;  c = idx & 15;  childp[p][c] = 0
    level[k] = level[p] + 1;  cand[k] = c;  parent[k] = p;  anc[k] = anc[p] | (1 << k)
    childp[k][c'] = level[k] < 6 ? best * softmax16(scale * scores[level[k]+1][c][c']) : 0
```
- Best-first by **joint path probability**: product of per-edge softmax-over-16 probabilities, each conditioned on
  the parent's candidate. Probabilities are multiplied; logs are not summed.
- Node order = selection order, so a parent always has a lower row index than its children. Maximum depth 7.
- `scale` is table+2660 (0 means 1.0). The host passes 1.0 for greedy and `MEGACAPYBARA_TREE_SHAPE_T` (default 1.0)
  for sampled requests.
- Sampled requests (table+2644 set): each node re-draws which candidates its children are, with
  `key[c] = t * score(c | parent cand) + Gumbel(hash(seed, c, node))` and successive argmaxes. The tree shape stays
  the greedy one; child identities become a sample without replacement from softmax(t*score) (INF for the
  "without replacement" reading; it matches what `Sampler::rrs` assumes, section 4). The host passes
  t = 1/(0.9*T) (constant 0.9f at 0x5ff010) and seed = conv seed + round * 0x9e3779b97f4a7c15.
- Outputs: `step_tokens[1..n]` (the verify step's input tokens); `depth[] / parent[] / anc[]` written **directly
  into the device parameter block** (section 3.0); tree bit set; `host_out = {tok[16], parent[16], cand_idx[16]}`
  (0xc0 bytes).
- The node budget enters only as `n`. Nothing else is budget-dependent.

### 1.3 GPU or host (READ)
- `DecoderApi::trees_on_gpu()` returns 1 (0x115a90; not overridden by the 27B Decoder).
- One conversation: `Engine::round_tree` (0xfcad0) calls `Decoder::verify_tree_gpu` (0x221610). The builder runs
  inside the verify step (`Decoder::forward` 0x21aab8-0x21ab06), so there is no host round trip between drafter and
  verify. After the step three device-to-pinned-host copies return the 0xc0 descriptor, the 0x1c00 pair scores and
  the 0x1c0 candidate tokens (`enqueue_verify` 0x21c550-0x21c5b7).
- Several conversations, or one conversation with a lookup hit: `Engine::round_forest` (0xff810) builds the trees
  **on the host** and calls `Decoder::verify_forest` (0x222240) with explicit parent arrays. The host build is a lazy
  best-first with a heap (lambda 0xd79e0): each node's 16 children are sorted by probability, the heap holds
  (probability of the next-best child, node, rank); a pop creates the child, pushes its sibling at rank+1, and opens
  the child if its level+1 < 7. Up to 16 rows per tree including the anchor (`MEGACAPYBARA_FOREST_MAXROWS`, clamped
  2..16).
- There is also `Decoder::verify_tree(tokens, parents, n, pos, out)` (0x219160), a host-built single tree with the
  same tables (n in 1..16 rows).

### 1.4 Comb vs best-first tree (READ)
- A comb is the same host loop restricted so that only nodes on the rank-0 line from the root are opened
  (0x100fd0): a chain plus single leaf alternatives at each chain node.
- It is selected by `Speculator::trees_chain_only()`, which is true only for the Flash-Next drafters. The 27B DFlash2
  drafter always gets the full best-first tree. CHANGELOG 41-46 and 426-431 (combs, "chain and leaves") are
  Flash-Next entries.

### 1.5 Dispatch in `Engine::round` (0x10be00) (READ)
- One conversation, greedy: `round_tree`.
- One conversation, sampled: `round_tree` only with `--draft-tree-sampled`, outside the loop-guard cool-down, and not
  while a think penalty is active during thinking. Otherwise the chain path.
- One conversation with a lookup hit passing the gate: `round_forest`.
- Several conversations: `round_forest` if `MEGACAPYBARA_FOREST` is not "0", `--draft-len` is 0 and every
  conversation is eligible. Otherwise chains.

## 2. Tree sizing per round

### 2.1 One conversation: `Engine::choose_tree_nodes` (0xdff70) (READ)
- Copies the pair scores to the host (one extra stream sync per round) and simulates the same best-first expansion
  with a max-heap, popping 15 nodes with depth at most 7. This gives node probabilities p_1..p_15 in builder order.
  (INF: the code assumes the GPU builder emits rows in the same order.)
- Exploration: the smallest k whose sample count is <= 1 is returned, so every size 1..15 is run twice first (the
  first sample is discarded).
- Otherwise it returns the k maximising `(1 + sum_{i<k} e_i) / tree_cost[k]`, where
  `e_i = min(acc[d]/pred[d] * p_i * conv.acc/conv.pred, 0.98, e_{i-1})`.
  - `acc/pred` per depth 0..6, kept separately for greedy and sampled, decay 0.999.
  - a per-conversation acc/pred pair, decay 0.98.
  - `tree_cost[k]` = EMA (0.9 old / 0.1 new) of the whole round's wall time in ms at k nodes.
- `MEGACAPYBARA_TREE_FIXED` set: use `--draft-tree` as n without sizing.

### 2.2 Forest: global selection in `round_forest` (lambda 0xde4e0) (READ)
- All nodes of all conversations are stable-sorted by calibrated value (the same e_i formula).
- For a prefix of k nodes: E = n_convs + sum of values; R = n_convs + k rows; R must be a multiple of 8 once above 8
  (`verify_row_step()` = 8). Pick the k maximising E / cost(n_convs, R). R is capped at min(decoder max rows, 120).
- Two candidate lists compete: at most 8 rows per conversation (costed by `round_cost`) and at most 16 rows per
  conversation (costed by `forest_wide_cost`).
- Cost tables:
  - `round_cost` (0xdd440): `cost1[rows <= 8]` for one conversation, `costN[n][rows/8]` otherwise.
  - Cold-start prior (0xdd380): `11 + 0.55*n + 0.17*max(rows-16, 0)` ms.
  - `forest_wide_cost` (0xddd20): its own table, falling back to `round_cost * 1.03`.
  - `note_round` (0xddda0): first sample per cell discarded, samples above 1.6x the old value ignored, EMA 0.9/0.1.
  - Unmeasured cells are forced once `prior_off` (0xdd620) sees a measurement below 0.6x its prior;
    `MEGACAPYBARA_NO_EXPLORE` disables this.
- The "a + b x rows" line fit (`lin_cost`, 0xdd3c0) is used only when `verify_row_step()` is 1, so **not for the
  27B**; the 27B uses measured tables per row count.
- This is the changelog's "competing for one shared verify step's rows by expected tokens per measured ms"
  (CHANGELOG 559-560) and explains the cold-start note (499-501).

### 2.3 Chains with `--draft-len 0` (READ, partly)
`choose_drafts` (0xdf4e0): depth d in 1..7 maximising `(n + sum of per-conversation confidences up to d) /
round_cost(n, n*(d+1))`.

## 3. Verification of a tree in the model

### 3.0 The step parameter block (READ; host copy Decoder+0xe8, device copy Decoder+0xa38, 0xc88 bytes)
Uploaded every verify step; almost every decode kernel takes it as its `int*` table.

| byte offset | field | meaning |
|---|---|---|
| +0 | pos[15] | position of each sequence's first step row |
| +60 | slot[15] | state / KV slot per sequence |
| +120 | kept[15] | rows kept per sequence (commit) |
| +180 | rope_delta[15] | RoPE offset per sequence |
| +240 | tree_bits | bit s set = sequence s is a tree |
| +244 | depth[120] | depth per step row (anchor 0, child = parent+1) |
| +724 | parent[120] | parent row, local to the sequence, anchor -1 |
| +1204 | anc[120] | ancestor bitmask incl. self, local bits: anc[i] = anc[parent] or (1<<i) |
| +1684 | path[15][16] | accepted path (row ids, path[0] = 0) per sequence (commit) |
| +2644 | sampled flag | |
| +2648 | float | inverse draft temperature for the builder's re-draw |
| +2652 | u64 seed | |
| +2660 | float | best-first score scale |
| +2664 | row_start[15] | first step row per sequence |
| +2728 | seq_of_row[120] | |

Limits (READ): 15 sequences, 16 rows per tree, 120 rows per step (0x78 at 0x222484). Evidence for the fills:
`verify_tree` 0x2191f1-0x219218, `verify_forest` 0x2224a1-0x222577, `commit_path` 0x21c9b1, `commit_batch` 0x21d401.

### 3a. Attention layers (READ, m12 + m18)
- K/V write: `attn_prep_kernel` / `attn_prep_mx_kernel` (m12) write each row's K/V at KV index `pos[seq] + local_row`,
  i.e. sequential node order, not depth.
- RoPE: position `pos[seq] + depth[row] (+ rope_delta)` when the tree bit is set, otherwise `pos + local_row`. The
  host only builds a separate rope table for steps above 96 rows (`Decoder::forward` 0x219670 `cmp r15d,0x60`), so
  ordinary tree steps take this inline branch.
- Mask: in m18, every `attn_verify_kernel` / `attn_verify_mx_kernel` variant loads `anc[row]` (table word 301+row).
  Key k is masked when `k >= end`, or `k > pos + qrow`, or
  `tree && k >= pos && !((anc[row] >> (k - pos)) & 1)`. The committed context is always visible; among the step's own
  rows only ancestors and self are visible.
- `attn_partial` / `attn_combine` / `attn_combine_warp` (m12) carry no tree fields; they merge partial softmax chunks.
- Keeping the accepted path: `kv_compact_kernel<bool>` (m12 21234-21754). Per sequence with the tree bit and
  kept >= 2: for i = 1..kept-1, `src = path[seq][i]`; if `src != i`, copy the KV row from `pos+src` to `pos+i`, in
  place and ascending. Row 0 never moves. RoPE needs no fix-up because path node i has depth i. `<true>` = paged KV
  (512-row pages through a page table), `<false>` = contiguous.

### 3b. DeltaNet layers (READ, m12; line numbers are m12.ptx lines)
Dimensions: 48 value heads per layer; q and k have 16 heads, each shared by 3 value heads; head dim 128. State S per
head is 128x128 FP16. Conv is depthwise kernel 4 over the 10240 q/k/v channels followed by SiLU; the verify-time conv
state is a 4-slot ring per channel, slot = absolute position & 3.

Recurrence (from deltanet_verify_kernel 17451-17971):
```
c     = silu(w0*x[t-3] + w1*x[t-2] + w2*x[t-1] + w3*x[t])
qh    = q * rsqrt(|q|^2 + 1e-6) * rsqrt(128);   kh = k * rsqrt(|k|^2 + 1e-6)
beta  = sigmoid(b);   alpha = exp(-softplus(a + dt_bias[h]) * exp(A_log[h]))
delta = beta * (v - alpha * S^T kh);   S = alpha*S + kh (x) delta;   o = S^T qh
y     = o * rsqrt(mean(o^2) + 1e-6) * silu(g)   -> MXFP8
```

Which kernel handles trees:
- `deltanet_verify_kernel` (17047-18628) is **chain only**: rows run sequentially with the state in registers.
- Trees go through `deltanet_verify_chunk_kernel<N,false>` and `deltanet_verify_multi_kernel<N,bool>`
  (N=4 read in full, 190289-194318; the others share the math).

Tree algorithm, one launch per layer; the stored state S0 and the conv ring are read once and **never modified**:
```
conv taps for row r at depth d = depth[r]:
    t-1 = d>=1 ? x[parent[r]]                 : ring[(pos+d-1)&3]
    t-2 = d>=2 ? x[parent[parent[r]]]         : ring[(pos+d-2)&3]
    t-3 = d>=3 ? x[parent[parent[parent[r]]]] : ring[(pos+d-3)&3]              (190964-191057)
L_r   = sum of log-alpha_j over the bits j of anc[r];   gm_r = exp(L_r)          (192316-192397)
kk[r][j] = k_r . k_j,   qk[r][j] = q_r . k_j   for j <= r                        (192436-192580)
Sk_r  = S0^T k_r,   Sq_r = S0^T q_r                                              (192602-193074)
if bit j of anc[r] is clear:  wk[r][j] = wq[r][j] = 0                            (193086-193106)
else: wk[r][j] = beta_r * ksc_r * ksc_j * exp(L_r - L_j) * kk[r][j]
      wq[r][j] =          qsc_r * ksc_j * exp(L_r - L_j) * qk[r][j]              (193110-193155)
delta_r = beta_r * (v_r - gm_r * ksc_r * Sk_r) - sum_{j<r}  wk[r][j] * delta_j   (193182-193264)
o_r     = gm_r * qsc_r * Sq_r                  + sum_{j<=r} wq[r][j] * delta_j   (193191-193277)
```
- This is exactly `S_r = alpha_r * S_parent + kh_r (x) delta_r` evaluated without materialising any per-row state:
  a chunked formulation in which intra-chunk interaction is restricted to ancestors by the `anc` bitmask. Siblings
  and cousins contribute nothing. In chain mode the same code uses a prefix sum for L and a full lower triangle.
- Contract implied by the kernel: parent index < child index; `anc` includes self; depth counts in-step ancestors only.
- Cost per row and head: two 128x128 mat-vecs against S0 (for k and q) plus O(n^2) scalar couplings (128-dim dot
  products) per head. No extra state memory, no state copies per branch.
- Records written per (row, head), 1036 bytes: un-normalised k[128], post-conv v[128], beta, the row's own alpha,
  the k scale (191121-191127, 192162-192166, 192306). Conv record per row: the raw layer input x, 10240 floats
  (191134).
- No FP16 store anywhere in `<N,false>`.

Template parameters:
- `N` (1/2/4/8/16) = compile-time maximum rows per sequence in the launch; shared arrays scale with N and N^2. The
  host dispatcher (`kernels::deltanet_verify` 0x406640 -> `dn_chunk_launch` 0x3fcde0) rounds the step's rows per
  sequence up: <=1, 2, <=4, <=8, else 16 (0x3fcea6-0x3fcec4).
- chunk bool: `<N,true>` has no tree arrays, writes no records and writes the state back in FP16: the
  verify-and-advance variant for rows that are certain to be kept (name meaning INF, differences READ).
  `<N,false>` is the speculative, tree-capable variant.
- `multi<N,bool>`: one CTA per (head, sequence), S0 staged by cp.async, the S0 x [k|q] products on tensor cores
  (mma m16n8k16, f16 -> f32), same tree arrays. The bool only adds an entry gate (`<8,true>` runs for 1..8 rows,
  `<16,true>` for 9..16, else returns). Used when the number of sequences reaches a threshold
  (`MEGACAPYBARA_DN_MULTI_MIN`, 0x3fde86); this is CHANGELOG 564 "DeltaNet verify of several conversations on the
  tensor cores".
- Launch shapes (READ, 0x3fcf50, 0x3fd5dc): chunk kernels grid (192, nseq) = 48 heads x cluster of 4 CTAs
  (32 v-columns each); multi kernels grid (48, nseq) with 0x8000 bytes dynamic shared memory.
- `MEGACAPYBARA_DN_VERIFY_SEQ` forces the plain sequential kernel; `MEGACAPYBARA_DN_SPLIT` (default on) is a second
  switch in the dispatcher (role not traced).

### 3c. Penalties and candidates per node
- GPU (READ, m14 `cand_max_kernel`): `PenaltyParams[seq] = {presence, repeat, pending_tok}`; the seen bitmask is per
  slot; penalty `l>0 ? l/repeat : l*repeat`, then `-presence`, for seen tokens or pending_tok. There is no per-row
  path list and no use of depth/parent/anc in m14.
- Host (READ, 0xfec30 in round_tree): for sampled requests the penalties are re-applied per node along its own path
  on the row's 64 candidate logits before `rrs`. So "each tree node penalized along its own path" (CHANGELOG 376,
  a Flash-Next entry) is host-side for the 27B.
- Greedy tree rounds call `verify_tree_gpu` with `Candidates* = NULL` and use the per-row argmax (`argmax_rows`,
  `enqueue_verify` 0x21c3ad). How a greedy request with a presence penalty gets path-correct argmaxes was not traced.

## 4. Acceptance on a tree

### 4.1 Greedy (READ, round_tree 0xfea20; round_forest lambda 0xd4f20)
From the anchor row, take the child whose token equals the target argmax of the current row; repeat until no child
matches. The forest version takes the deepest matching path recursively. The correction token is the argmax of the
last accepted row.

### 4.2 Sampled: `Sampler::rrs` (0x1438d0-0x1442cf) (READ)
`int rrs(logits, cand_ids, ncand, kids, nkids, q, q_tokens, nq, int* out_token, int tail_token)`.
Call sites: 0xfd5fe (round_tree), 0x104c81 and 0x106992 (round_forest); nowhere else.
Arguments at the call (READ, fork C): target side = the row's 64 candidate logits and tokens; `kids` = the node's
child tokens in row order; q = softmax(pair-score row / (0.9*T)) over all 16 candidates of that level, with the
level's 16 tokens; `tail_token` = -1 in round_tree, the lookup-tail token in round_forest.
```
p = distribution(logits)                      # target probabilities after the request's sampling settings
if tail_token >= 0 and p[tail] > 0:           # one-hot proposal, tried first
    if u() < p[tail]: return -2               # tail accepted
    p[tail] = 0;  p /= (1 - p_tail)
r = copy(q)
for i in 0..nkids-1:
    tok = kids[i]
    if tok in q_tokens and r[tok] > 0 and p[tok] > u() * r[tok]:  return i       # accept w.p. min(1, p/r)
    p = normalise(max(p - r, 0))              # residual target (aligned by token id); stop if the sum is 0
    r[tok] = 0;  r = normalise(r)             # proposal with the rejected token removed; stop if the sum is 0
*out_token = draw from p;  return -1          # nothing accepted: fresh token from the final residual
```
- u = mt19937_64 output * 2^-64 (constants at 0x646e20, 0x646e18).
- This is recursive rejection sampling for children drawn **without replacement** from q: accept with min(1, p/r);
  on rejection p <- norm((p - r)+) and r <- r with the rejected child zeroed and renormalised. q is the drafter's
  full 16-candidate distribution at temperature 0.9*T, not a one-hot and not a top-k sample list.
- It is lossless only if the children really are a without-replacement sample from that q in that order, which is
  what the builder's Gumbel re-draw provides (section 1.2). The changelog's reason why this holds for DFlash2 under
  any parent: "the drafter's pair scores hold under every parent" (CHANGELOG 43-44).
- INF: the q temperature in round_forest's call was assumed to be 0.9*T as in round_tree; not traced.

### 4.3 Block verification (READ)
`Sampler::block_verify` (0x1442d0) implements Sun et al. block verification:
`P_i = min(1, P_{i-1} * p(x_i)/q(x_i))`, residual mass `R_i = sum_y max(0, P_i*p_i(y) - q_i(y))`,
`h_i = R_i / (R_i + 1 - P_i)` (h_n = P_n), keep the last i with u <= h_i, then draw the correction token from
norm(max(0, P_tau*p_tau - q_tau)). Its only call site is 0x10ed25 in `Engine::round`: **chains only**. Trees and
forests use `rrs`. `Sampler::speculative` (0x143470, single-draft Leviathan test) has no call site.

## 5. Commit of the accepted path

Host: `Decoder::commit_path(path, len, callback)` (0x21c8c0); forest: `commit_forest(paths, counts, callback)`
(0x21cdb0). Engine passes the path rows and kept+1 (the anchor row is always kept). (READ)
1. Validation: path[0] == 0, each parent[path[i]] == path[i-1] (0x21c8f8-0x21c952).
2. Path uploaded to the device table at +1684 (0x21c9b1).
3. Drafter taps: for i >= 1 with path[i] != i, device copy of tap row path[i] to row i (0x21c9f0-0x21ca43), so the
   accepted rows' taps are rows 0..len-1.
4. Callback: `drafter->add_context(kept+1, pos)` (tree, 0xd4dd0) or `add_context_rows` (forest, 0xd4e00), which
   consume those tap rows.
5. `commit_batch` (0x21d360): kept counts to table +120, then **one** `deltanet_commit_kernel` launch for all
   DeltaNet layers (grid x = head, y = layer, z = sequence; m12 18778-20083):
   - `row_i = tree ? path[seq][i] : i` (19118-19121).
   - For each kept row in order it **replays the recurrence from the records**: kh = rec.k * rec.kscale;
     delta = beta*(v - alpha*S^T kh); S = alpha*S + kh (x) delta (19154-19444). It does not reuse verify's deltas
     and is not a closed-form rank-c product. (The changelog's "one rank-c update from verify's records", line
     228-229, is a Flash-Next entry.)
   - S is held in FP32, clamped to +-65504 and rounded to FP16 once at the end (19459-19747).
   - Conv ring in the same kernel: for the last min(n,4) kept rows, `ring[ch][(pos+i)&3] = xrec[row_i][ch]`
     (19757-20060).
6. `kv_compact` on the K and V buffers (FP16 KV: 0x200-byte rows; MX KV: a codes buffer and a scales buffer)
   (0x21cac7-0x21cc4c), as in 3a.
Rejected rows need no cleanup: verify never modified S or the ring, and their KV rows are overwritten or lie beyond
the new position.

## 6. Lookup branches (READ unless tagged; all in round_forest)
- `lookup_chain` (0xf2790): a per-conversation trigram hash over its token history returns the continuation (up to
  15 tokens for the forest) and the backward match length (counted up to 64).
- Gate (`lookup_gate` 0xdd5e0): match length >= 16, or recent lookups keeping >= 2.0 tokens on average.
- Confidence c = clamp(kept/predicted, 0.3, 0.97); 0.85 until the predicted sum exceeds 4.0.
- "Raised pair scores within the drafter's rows" (0x1012a0): for each level d < min(len, 7) where the copied token is
  among that level's 16 candidates, its score under the previous copied candidate is raised so that its softmax
  probability is at least c: `s >= (ln(c/(1-c)) + logsumexp(other 15)) / T`. Merging stops at the first level where
  the copied token is not a candidate. Because q in `rrs` is computed from these same (raised) scores, sampled rounds
  stay lossless (INF for the "same scores" link; the changelog states "sampled rounds lossless", line 398).
- "A deterministic tail past them": copied tokens not covered by tree rows become a chain of extra rows under the
  last lookup row. Their values decay by c per token, the total lookup depth is at most 15, and they compete in the
  same global selection as tree nodes. In `rrs` the tail token is the `tail_token` argument: a one-hot proposal tried
  before the node's other children (return -2).
- Off switch: `MEGACAPYBARA_LOOKUP=0`.

## 7. Checklist of components a tree touches

GPU kernels (27B, module m12 unless noted):
1. Drafter: `selector_pairs_kernel` (7x16x16 pair scores), candidate token lists, `selector_walk_kernel` (chain,
   q, confidence) (m16).
2. `build_draft_tree_kernel`: best-first expansion, Gumbel re-draw for sampled requests; writes step tokens and
   depth/parent/anc.
3. Step table with tree_bits, depth[], parent[], anc[], path[], kept[], row_start[], seq_of_row[].
4. `attn_prep(_mx)_kernel`: K/V write at pos+row, RoPE at pos+depth.
5. `attn_verify(_mx)_kernel` (m18): ancestor-bitmask masking of in-step keys.
6. `deltanet_verify_chunk_kernel<N,false>` / `deltanet_verify_multi_kernel<N,bool>`: ancestor-restricted chunk
   formulation, conv taps through parent hops, per-row records (k, v, beta, alpha, k scale) and conv-input records.
7. `deltanet_commit_kernel`: replay of kept rows by path from the records, single FP16 rounding, conv-ring update.
8. `kv_compact_kernel<paged>`: move accepted rows to pos+1..pos+kept-1.
9. Tap rows for the drafter: compaction of accepted rows (device memcpy), then the drafter context update.
10. Output heads: `argmax_rows` per row (greedy) or `topk_candidates` (64 candidates per row) with penalties (m14).

Host functions:
11. `Engine::round` dispatch; `round_tree`; `round_forest` (host best-first build, global selection, lookup merge).
12. `choose_tree_nodes`, `round_cost`, `forest_wide_cost`, `note_round`, `round_prior`, `prior_off` (cost tables,
    acceptance calibration per depth and per conversation).
13. `Decoder::verify_tree_gpu`, `verify_tree`, `verify_forest`, `enqueue_verify`, `forward` (builder launch,
    table upload, read-backs), `kernels::deltanet_verify` / `dn_chunk_launch` (variant selection).
14. Acceptance: greedy walk; `Sampler::rrs` with per-path penalties for sampled requests.
15. `Decoder::commit_path` / `commit_forest` / `commit_batch`; `Drafter::add_context` / `add_context_rows`.
16. `lookup_chain`, `lookup_gate`, lookup statistics.
17. `LoopGuard` cool-down gating of sampled trees.

Environment switches seen: `MEGACAPYBARA_TREE_FIXED`, `MEGACAPYBARA_TREE_SHAPE_T`, `MEGACAPYBARA_FOREST`,
`MEGACAPYBARA_FOREST_MAXROWS`, `MEGACAPYBARA_NO_EXPLORE`, `MEGACAPYBARA_LOOKUP`, `MEGACAPYBARA_DN_VERIFY_SEQ`,
`MEGACAPYBARA_DN_SPLIT`, `MEGACAPYBARA_DN_MULTI_MIN`, `MEGACAPYBARA_NO_PDL`.

## 8. What a tree costs for the recurrent layers (summary for Radiance)
- No per-branch state copies and no state writes during verify. Per row and head: two 128x128 mat-vecs against the
  unchanged stored state, plus dot products with earlier rows of the step (masked by ancestry).
- Per row and layer, the records are 48 x 1036 bytes plus one 10240-float conv input row.
- The only tree-specific inputs are three small int arrays (depth, parent, ancestor bitmask) and, at commit, the path.
- Commit is a sequential replay of the kept rows (at most 16) from the records, in FP32, with one FP16 rounding.
  Consequence: within a round the kept rows are not rounded to FP16 between each other, unlike token-by-token decode.
- Conv: three parent hops per row in verify; ring update from the conv-input records at commit.

## 9. Changelog evidence (line numbers in CHANGELOG.txt)
- 1525: "Draft trees" first appear in 0.90.04; 1522: "a tree draft in 933 instead of 1,052 microseconds";
  1516: "DFlash2: confidence per draft, for per-conversation draft lengths".
- 553-555 (1.28): "the DFlash2 drafter's guesses as trees (--draft-tree 7, the server's default), several agents'
  trees sharing one verify step".
- 559-562 (1.27): "every agent's best-first draft tree (up to 16 rows each), their guesses competing for one shared
  verify step's rows by expected tokens per measured ms (greedy and sampled). Against 1.26: 12 agents code +26%,
  prose +20%; one agent code +5%, prose +10%."
- 564: DeltaNet verify of several conversations on the tensor cores (27B 12 agents +11%).
- 570: fixed "the 35B's tree / forest commits moved other slots' KV rows".
- 499-501: "the draft forest sizes the trees from the step times it has measured, so a server just started read
  ~10-20% low".
- 397-401: lookup branches: "merged into the draft forest (raised pair scores within the drafter's rows, a
  deterministic tail past them; sampled rounds lossless)"; one agent +8% / +26% on synthetic edits, about +3% on
  recorded real work.
- Flash-Next entries (different decoder, for context only): 41-46 (combs), 228-229 (rank-c commit), 241-246 (lookup
  rounds for MTP), 373-376 (trees sized by measured row cost, node penalties along the path), 419-425 (block
  verification with the MTP's top-16 as q), 426-431 (forest of combs, tree descriptor "attention, indexer and rope by
  depth, DeltaNet and the PLE conv along the path").

## 10. Not determined
- Greedy requests with a presence/repeat penalty: how per-row argmaxes are made path-correct in tree rounds
  (GPU penalties are per sequence; the host per-path re-application was only seen on the sampled path).
- `attn_verify_mx_kernel<A,B,C,b1,b2,b3>` template parameters (A, B look like K/V MX formats and b3 like paged KV;
  C, b1, b2 not decoded).
- The q temperature used in round_forest's `rrs` calls (assumed 0.9*T).
- Whether the GPU builder's node order is always identical to `choose_tree_nodes`' simulated order (assumed by the
  statistics code).
- Writers and decay constants of the lookup statistics; the exact value cap for lookup-tail rows; how tail rows are
  numbered inside the VerifySeq.
- Exact arrays passed to `verify_forest` / `commit_forest` / `add_context_rows`; `choose_ragged`, `Engine::advance`,
  `set_draft_len` were not read.
- Role of `MEGACAPYBARA_DN_SPLIT` and of the position-offset parameter (P13) in tree launches; the exact
  `MEGACAPYBARA_DN_MULTI_MIN` default.
- Tie rules in the host heap/sort (only plain comparisons seen); the GPU builder breaks ties toward the lower index.
- `deltanet_fused_kernel` was not re-read in detail (recurrence taken from deltanet_verify_kernel); the 35B (m35)
  variants were not checked.
- No measured per-kernel timings for tree rows vs chain rows: the changelog only gives end-to-end gains.
