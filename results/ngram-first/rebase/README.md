# Rebase and validation, 2026-11-09

Rebased all 96 local commits onto `451b136874084650992668bed9e8662deb58de88`
(Radiance 1.17.0, ABI 37). Original tip: `backup/ngram-first-pre-rebase-20261109`.
Upstream native sampler, drafter tree, device bookkeeping and kernel implementations
supersede the older local versions; deployment files, experiment sources and raw
receipts remain in the branch. `conflict-resolutions.jsonl` records the native-file
choices made while replaying historical optimization commits.

Active CPU-first routing, critic admission, strict tools, Glimmer support and runtime
memory controls are retained. The cascade uses upstream's shared eight-candidate
coupling state and refuses native tree heads and standalone `--spec-ngram`.

Fresh host build: `build/rebased-validation`, Release, HIP off, FFmpeg off.
All 11 selected C++ suites passed: 932 cases / 1,804,246 checks. The 36 existing
Python memory-budget, critic and preview-search tests passed with the existing
context-spanning virtualenv (which supplies aiohttp). See `host-final.log`,
`host-validation.json` and `python-tests.log`.

Resolved validation failures: the plain BF16 drafter fixture no longer claims FP8
quantization; admin authority tests set upstream's `raw_peer` socket field; coupling
fixtures use upstream's eight-candidate law. Memory tests need `radtest_rows` built
alongside the targeted binaries. Historical old-interface forest scheduler tests
are archived in `experiments/megacapybara/legacy-scheduler-tests.cpp`; upstream's
native tree scheduler tests remain active.

ABI30 throughput measurements live under `../gpu/` and do not establish ABI37
performance. The separate fresh GPU build is `build/rebased-gpu` (ROCm 10 compiler,
gfx1201, Release). Its matched GPU validation is recorded here separately.
