# Native DFlash serving validation

Build the normal engine, plugins, and compiled benchmark runner:

```sh
scripts/build-native-r9700.sh
python3 tools/dflash/launch.py --out results/dflash/NEW_RUN
```

The launcher starts and stops only its isolated benchmark process. It does not
activate or restart the production service. It pins the executable, plugins,
model, profile, prompts, and runner, and reserves the critic slot and GPU headroom.
Use a fresh output directory. GPU measurements are serialized by the shared lock.

`linear` is the native Qwen DFlash block chain. `mc-block` is a compatibility alias.
`forest` enables experimental adaptive branching, with the same native chain on
rounds that do not branch. Sampled forest qualification is still in progress.

For the focused adaptive-forest iteration:

```sh
python3 tools/dflash/launch.py --profile tools/dflash/profiles/native-forest.json --suite tools/dflash/one-case.json --out results/dflash/NEW_FOREST_RUN
```

These profiles use `build/native-main`; production uses a frozen native-main
bundle. See [decode modes](../../docs/SWIFT_DECODE_MODES.md) for release selection. The one-case suite fixes
`reason-schedule`, seed 44, sampled T1/top-k20/top-p.95 and a 1,024-token cap.
Use an unused local port if a recent run still occupies its socket.

For iteration, use one prompt and one seed, with a short output cap. The suite's
optional `seed` defaults to 42. Short runs diagnose behavior; they cannot establish
sustained throughput. `suite.json` retains the full six-prompt, five-repeat, 4K
acceptance workload for the later regression screen. `regression-8k.json` and
`completed-answers.json` cover long-context regression and completed-answer checks.

The summarizers distinguish incomplete runs, early natural stops, short caps,
quality checks, and throughput acceptance. `migration_parity.py` compares exact
outputs only for migrations of the same algorithm. Different sampled algorithms
require joint distribution checks, not fixed-seed identity.

Historical experiment entry points forward here. Runtime code and this runner
have no dependency on an experimental plugin overlay.

`profiles/native-forest-nine.json` selects the nine-active-row forest using
`--dflash-tree-nodes 16` kernel capacity. The trained drafter remains seven tokens.
This is an experimental capacity option, not a demonstrated throughput improvement.

For decode-only configuration screening, `decode-screen.json` uses roughly 5K
input tokens, 512 output tokens and verified prefix-cache hits. The runner warms
each exact prompt and records the remaining prefill separately. The cascade suite
switches request-level `draft_ngram_tokens` between 0, 7 and 15 in one resident
process; profile order rotates across repetitions. Its startup profile is
`profiles/decode-cascade16.json`. Ordinary DFlash2 controls are `decode-df8.json`
and `decode-df16.json`; their distinct neural graphs warm separate caches.
`decode-df32.json` is a retained rejected candidate: the current Qwen35 GDN replay
layout cannot safely verify 32 rows, and startup refuses it.

Use `decode_profile_summary.py --run LABEL=MEASUREMENTS --out REPORT.json` (repeat
`--run` for each completed run) for a table of medians, ranges and cache hits.
For confirmation, set `output_tokens: -1`, `ignore_eos: false`, and a higher
`prompt_tokens`; natural EOS and context-limit stops are recorded distinctly.
See [current experiment gates](../../docs/OPEN_WORK.md#decode-and-forest-experiments).
