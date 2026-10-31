# Native adaptive forest work in progress

**Production update:** the user-authorized native-main release and llama-swap activation
are recorded in [the deployment receipt](radiance-native-production.md). Statements
below about staging without activation describe the earlier work.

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
state optimization; and the sustained 150 tok/s acceptance gates. Sixteen active rows remain disabled; a nine-row template now uses the wider kernel capacity. Do not infer completion from the presence of these code paths.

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


## Nine-row branch capacity

The sixteen-capacity option now runs nine physical verification rows: the anchor,
all seven trained primary draft tokens, and one alternate. Logical depth remains
at most seven. Dedicated proposal storage keeps the alternate out of the trained
eight-row drafter buffer. Target output, attention, convolution, recurrent-factor
packing and sampler capacities were extended together. Ordinary chain rounds keep
the existing eight-row kernel specialization. This does not enable sixteen active
attention rows.

Focused gates passed: 1.5 million completed-sequence host samples (9,588,230 checks),
8,192 GPU/CPU sampling decisions covering both widths, every node in three native
state fixtures including production head counts and warm selected-path continuation,
18 attention nodes with sibling poisoning and FP64 references, and nine scheduler
commit/continuation cases (184 checks). State/convolution outputs matched the frozen
native serial plugin exactly. These are component gates, not full-model qualification.

The first nine-row schedule run measured **108.441 tok/s**, 1,024 tokens with no early
stop. It made 293 rounds, including 23 trees and two alternate commits. The chain
control made 270 rounds at 118.490 tok/s. Average full round times were approximately
32.19 ms and 31.97 ms respectively. This single sampled run changed the generated
sequence; it does not isolate a causal effect on expected yield. Preserving the
seventh draft token alone did not produce a serving improvement.

The next admission revision charges the measured incremental tree time, expressed
in expected chain tokens, as well as the lost seventh token for eight-row trees.
Timing uses completed-round wall intervals, including host work, and only previously
committed observations. Sparse exploration remains enabled. Production is untouched.


The first timing threshold measured 110.792 tok/s on the same case. Review then
identified transition costs being charged to neighboring chain rounds. The current
estimator includes the entry interval, tree intervals, and exit interval and compares
the episode with steady chain intervals. This remains an observational heuristic,
not a controlled estimate of causal overhead.

Sampled forests now reuse the native selector's primary tokens and stored FP32
conditional probabilities. They draw only the alternate from the fork distribution
with its primary child removed. The packet checks sequence, seed, draw base, temporal
round, support, and token membership before publishing. Padded supports are accepted;
a point-mass fork retains the preselected primary verification procedure with rescue
disabled, rather than choosing another verifier after seeing the sampled prefix.
The focused GPU probe passed 8,192 decisions, including 4,096 primary-reuse cases,
plus stale-identity and singleton/two-token support checks.

The first native-primary reuse run measured 104.291 tok/s (306 rounds, eight tree
rounds, zero selected alternates). Primary acceptance still used different random
coordinates from the established chain; the following revision aligns primary
acceptance and primary residual/bonus draws with native request-position coordinates.
Alternate proposal/acceptance/bonus randomness remains in separate domains. This
reduces a comparison confound; fixed-seed identity is not a distributional proof.

The native-coordinate revision measured 111.036 tok/s (1,024 tokens). The
primary-only diagnostic measured 110.820 tok/s but is not an uninstrumented result.
Across the new full 1,024-token runs, minimum observed free VRAM stayed above
6.0206 GiB. No production activation occurred.

A paired 64-token trace located the first differing proposal at output 31, despite
matching earlier round boundaries, draw bases, and seven-row coupling bindings.
Selected target taps already differ before the first tree commit (relative L2
0.03178 across the two captured rows); within each run, identity-path packing is
bit-exact. This rules out packing as the origin of that observed drift, but does
not yet establish whether its cause is acceptable kernel arithmetic or a defect.
The native packed and tree attention routes group queries differently. Captured
serving-shape replay is used to localize this before further admission tuning.

The first attention capture failed in diagnostic code that attempted to read an
absent optional scale buffer. Its failed receipt is retained. Capture now honors
the attention kernel's unit-scale default. These diagnostics do not change normal
serving profiles.


## AMD architecture pivot: measured opportunity before more trees

The first captured attention call replayed with exact selected-node agreement
between tree and packed routes on identical inputs. Broader numerical localization
is paused in favor of the user's requested short performance iterations.

The native chain now has an opt-in shadow diagnostic (`native-chain-shadow.json`,
requires `--profile-ops`). It computes seven-primary expected length, recomputes
six-primary terminal acceptance, and estimates alternate rescue at depths 0–4.
No proposal, verifier decision, or committed token is changed. EOS and output caps
are omitted: lengths are optimistic, but their difference is not a guaranteed
bound. This is diagnostic evidence, never throughput evidence. Normal kernels use
a separate compile-time specialization without shadow calculations.

`schedule-shadow-v3` completed 1,024 tokens in 270 rounds, exactly matching the
chain control's token stream. Expected seven-primary length was 3.789027; six-primary
length was 3.679738. Fixed-depth net changes, including truncation cost, were
[-0.026624, -0.035305, -0.039973, -0.059925, -0.087738] tokens/round.
An oracle choosing the best fork or retaining the chain each round gained 0.280884
expected tokens/round (7.4%). There were 203 positive opportunities, 151 above 0.1,
and 60 above 0.5. This oracle uses current target information unavailable to a
history-only admission policy. It does not predict a deployable speedup or establish
150 tok/s. Raw observations and the analysis script are retained.

The first shadow attempt failed with a device error after adding device printf;
its receipt is retained. Host-buffer readback with graph capture disabled succeeded.
A second launch attempt encountered a busy port before starting a server.

An exact nine-wave attention specialization replaced sixteen waves experimentally,
keeping per-query isolation. `schedule-nine-wave-v1` measured 110.463670 tok/s on
the same 1,024-token case, versus 111.035658 for `schedule-native-draw-v1`.
This single comparison demonstrated no gain. The nine-wave specialization was
reverted; its receipt and tested source patch are retained. No production service
was started or restarted.

Decision: do not tune fixed-depth eight-row branching or increase probing frequency
on the general-tree execution path. Investigate a native packed primary chain plus
a specialized alternate, retaining all seven primary proposals. Attention staging,
GDN parent reconstruction, and complete entry/exit episode cost must be considered
together. This is the next implementation direction, not a completed optimization.
