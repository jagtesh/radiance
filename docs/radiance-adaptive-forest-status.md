# Native adaptive forest work in progress

2026-10-31. Native migration baseline committed as `1517c534`; its 60 sustained
streams and 12 long-context regression streams match the previous proven build.
The frozen release has not been restarted into production. Subsequent native
consolidation and adaptive sampling work described here is implemented but not
qualified as a throughput improvement.

The Qwen DFlash2 chain now declares the proven native block selector directly.
The engine discovers the producer protocol and selects its matching verifier.
`mc-block` aliases `linear`; forest fallbacks use that same chain. The benchmark
runner and validation tools live in `tools/dflash` and build through CMake.

Implemented in the current working tree:

- A device-resident private proposal packet retaining parent/depth, tokens,
  original conditional Q, seed, request identity, and draw generation.
- Ordered sibling sampling without replacement from actual conditional Q.
- Native RRS over the full 1024-entry filtered target plane, including residual
  P-Q subtraction and remaining-Q renormalization after each rejected sibling.
- Logical-depth sampler positions, distinct proposal/acceptance/residual random
  domains, and selected-path publication without greedy-verifier overwrite.
- EOS/cap terminal handling and stale-packet rejection before state packing.
- Full-chain issue-ahead preserved; attempted topology transitions serialize.
- Unsupported request transforms use the native chain before tree proposal.

The current sampled verifier retains maximal block verification over the entire
six-token primary path, including across a fork. Only when that verification
terminates at the fork does it speculate against the block's actual residual,
using the alternate's without-replacement conditional Q. Acceptance then permits
a target bonus from the alternate leaf. Primary acceptance never reads the
alternate or shares its acceptance randomness. This replaces the earlier
split-stem hybrid, which lost block acceptance opportunities at every fork.

Admission uses only earlier successfully committed rounds. Most low-yield
opportunities remain full chains. Unknown depths receive sparse probes; measured
extra-token opportunity is compared with the full chain's observed seventh-draft
acceptance. Feedback is zero when the block terminates elsewhere, and excludes
EOS/cap cases without room for a bonus. This is a bootstrap profitability screen,
not a proven optimal policy. Per-step feedback is copied before proposal scratch
reuse, checked against its sequence, and consumed only after scheduler commit.
The next proposal is already issued, so feedback has an extra round of lag.

Validation so far: a host joint proposal/RRS test passed 300,000 completed small
vocabulary sequences with adaptive topology, EOS, caps, and repeated rounds. The
native GPU proposal/verifier matched the CPU decision oracle on 4,096 packets,
including alternate commits, and rejects stale ownership without output writes.
These are component/joint-law checks, not a claim of full serving qualification.

The first sampled scheduling smoke run completed 1,024 output tokens, used ten
tree rounds, and committed an alternate branch. It measured 102.552 tok/s and did
not demonstrate a speedup. That first five-primary-plus-two-alternate template
was replaced by the six-primary-plus-one-alternate template described above.
The current iteration stays on sampled `reason-schedule`, seed 44, approximately
2K prompt tokens. Broad sweeps and deployment are deferred until this case improves.

Still pending: a measured winning admission policy; full engine distribution and
node/continuation validation; lifecycle coverage for sampled trees; compact branch
state optimization; and the sustained 150 tok/s acceptance gates. Sixteen-row trees
remain disabled. Do not infer completion from the presence of these code paths.

The six-primary template reached 105.682 tok/s on the same short case. Preserving
native block verification along uninterrupted stems (RRS only at forks) raised
that to 114.292 tok/s. A matching plain-chain control measured 118.490 tok/s, so
this remains slower than the reference. The hybrid joint-law host test passed
another 300,000 completed sequences; the GPU/CPU decision probe passed again.
These diagnostic timings are iteration feedback, not sustained qualification.

Additional same-case iterations (1,024 output tokens, single measurements,
diagnostics enabled; not sustained qualification):

| Variant | tok/s |
| --- | ---: |
| Six-primary hybrid baseline | 114.292 |
| Full chain control | 118.490 |
| Five-primary plus two-alternate hybrid | 112.027 |
| Lagged sequential rescue policy | 109.241 |
| Rescue policy charging lost primary tail | 112.109 |

The alternate continuation diagnostic averaged 0.793 acceptance on eight reached
alternate leaves, versus four full-primary-tail exits. That justified the 5+2
trial, but the serving result did not improve; the topology was reverted.
Scalar temperature/coupling calibration likewise did not reveal a substantial
improvement. Raw receipts, including losing variants, remain under
`results/dflash/20261031-adaptive-forest`.

The new whole-primary-block/residual-alternate composition passed three million
completed-sequence samples across both 6+1 and 5+2 topologies and every fork depth,
with EOS and cap handling. Its GPU/CPU decision comparison passed 4,096 cases
across all five fork depths. Full-model lifecycle/distribution coverage remains
pending. No production activation has occurred.

The whole-primary implementation measured 113.643 tok/s with diagnostics and
113.909 tok/s after removing obsolete calibration work and disabling diagnostic
logging. Both are single short runs of the same schedule case; neither beats the
118.490 chain control. Native architecture checks passed 239,803 checks across
174 cases. The final private packet revision passed the 4,096-case GPU comparison.
The committed native profiles and `tools/dflash/one-case.json` reproduce this
focused loop. Production still points at the previously frozen release.
