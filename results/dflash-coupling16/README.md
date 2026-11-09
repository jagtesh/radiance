# Current upstream DF16 coupling comparison

User request, verbatim: "You can try the coupling. I believe there are couples.
Actually, there's a few different ones we tested, so I don't know which one this is."
After the cache impact was explained, the user authorized: "yes you may do anything
necessary". The experiment temporarily stopped the router and discarded resident
Swift KV. Serving was restored after failures and at completion.

## Decision

Leave production coupling **off**. The current upstream variant produced mixed
5K results and did not improve either 70K sampled fixture. This is a bounded screen,
not proof that every coupling design or sampling configuration is slower. The
selected DF16 deployment default remains unchanged for all downloaded DFlash models.

| Context | Task | Sampling | Coupling off tok/s | Coupling on tok/s | Change |
| ---: | --- | --- | ---: | ---: | ---: |
| 5K | Coding | greedy | 123.76 | 122.91 | -0.7% |
| 5K | Coding | sampled | 130.55 | 120.26 | -7.9% |
| 5K | Reasoning | greedy | 157.20 | 156.29 | -0.6% |
| 5K | Reasoning | sampled | 112.07 | 118.21 | +5.5% |
| 70K | Coding | greedy | 99.75 | 98.57 | -1.2% |
| 70K | Coding | sampled | 75.32 | 70.42 | -6.5% |
| 70K | Reasoning | greedy | 96.27 | 95.68 | -0.6% |
| 70K | Reasoning | sampled | 101.29 | 85.85 | -15.2% |

5K values are medians of three seeds; 70K has one seed per cell. All 32 measured
requests reached 512 output tokens, with native timing separating decode from
prefill and verified prefix hits. Sampled continuations change with coupling, so
these are observed request rates, not an isolated overhead comparison or a quality
verdict. Greedy outputs match all 512 token IDs in all eight paired cases.

## Mechanism and implementation

This tests current upstream `--draft-coupling on`, with the Qwen DFlash2 walk
publishing an eight-candidate probability law per proposal, Q temperature 0.6.
It is distinct from the older local automatic top-16 coupling path and the
MC-protocol/block/forest prototypes. The ABI37 rebase replaced those older native
implementations. Historical performance percentages are not used here.
See [the implementation guide](../../docs/DFLASH_COUPLING.md).

The current coupling code previously capped temporal proposal rounds at 8. DF16
needs 15. Raised that temporal bound to 16 and rebuilt the engine, architecture and
kernel plugins together in the experimental frozen bundle
`build/releases/dflash-df16-coupling16-abi37-20261109`. The probability shortlist
remains eight candidates; draw/state wire sizes remain 32/152 bytes. Production
launch profiles still use the previously selected common DF16 bundle with coupling
off. No experimental default was promoted.

The new regression covers binding every DF16 proposal with a pitched input,
correct output positions, an output guard row and rejection of a stale final
round. Existing coupling law and sampler integration suites passed too.

## Settings and validation

| Setting | Value |
| --- | --- |
| GPU | One R9700, gfx1201, native AQL |
| Target | Same Swift MXFP4/DFlash2 archive in both modes |
| Speculation | Fixed DF16, 15 proposals; CPU-first off |
| Model operating context | 98,304 |
| Context fixtures | Coding 4,920/69,930; reasoning 4,905/69,995 tokens |
| Concurrency | One normal stream, one unused critic reservation |
| GPU reserve | 6,272 MiB |
| KV | FP8; prefix caching enabled; measured cache-hit required |
| Checkpoints | Eight slots, interval 2,048 |
| Sampling | Temperature0 or1, top-k20, top-p0.95; seeds 42–44 at 5K,42 at 70K |
| Thinking | Disabled consistently in both modes |
| Outputs | 512 tokens per measured request;32-token warmup immediately beforehand |

All engine, model, architecture, kernel and registry hashes match across all four
runs. Matched prompt hashes are enforced. The benchmark binary was rebuilt after
the initial5K baseline to fix only prompt-size probing; inference artifacts and
generation requests are unchanged. All greedy parity checks pass. Each phase's
source, binary hashes and requests are retained in its launch/harness receipts.

Both 70K phases also passed forced strict-tool calls at temperatures0 and 1 plus a
conversation-continuation check. Tool requests exercised speculative proposals.
Device logs explicitly confirm `spechub_mtp_couple_verify`, `domain device`, with
15 bound rows. Five host suites passed: dflash coupling, MTP binding plan, sampler,
spechub coupling and spechub DFlash coupling. See `validation/`.

At70K, sampled coding acceptance fell from 17.49% to 16.64%, with round time48.10 ms
versus 48.69 ms. Reasoning acceptance fell from 26.28% to 21.26%, with round time48.49 ms
versus 48.78 ms. Thus this proposal law did not improve useful yield on these samples;
the extra round cost was small compared with the underlying long-context work.
Different sampled paths/seeds can change these outcomes: neither improvement nor
regression is qualified across arbitrary OpenCode requests.

No natural-stop,2K-output, sustained, co-residency or broader quality qualification
was run for this candidate because it did not show a consistent screening benefit.
Forced-tool checks establish bounded API behavior, not all OpenCode tool schemas.

## Execution and receipts

The initial attempt completed the 5K control but encountered server-side port
reuse. The next attempt found that prompt-size search could overrun model
admission before reaching a valid70K prompt. Fixed both harness issues: choose a
fresh local port per phase and treat oversized growth probes as search bounds.
Failed attempts and automatic restoration receipts are archived under `attempts/`.
Completed controls were retained rather than rerun. Context-rejection lines during
later size probing are expected bounds, not failed measured completions.

Raw runs: `off-5000/`, `off-70000/`, `on-5000/`, `on-70000/`.
`comparison.json` records acceptance, round times, ranges, cache counts and greedy
parity. `batch.json` confirms final router/Swift restoration with the normal DF16
profile. The router and backend were healthy and idle at final inspection.

Reproduction uses `tools/dflash/prepare_coupling.py`, the experimental matched
bundle, `tools/dflash/coupling_batch.py --run` and
`tools/dflash/summarize_coupling.py results/dflash-coupling16`. The batch requires
authorization to stop serving and discard KV; `--resume` retains passed phases.
Use fresh output paths for a new scientific repeat rather than overwriting receipts.
