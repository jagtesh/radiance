# Swift DF16 default selection — 2026-11-09

The user requested a notable mode-switching note and then neural DF16 as the
default. Guide: [SWIFT_DECODE_MODES.md](../../docs/SWIFT_DECODE_MODES.md), linked
from the main README, script guide, router guide and native deployment notes.

The saved selection is `df16`: fifteen neural proposals plus an anchor, CPU-first
cascade off, fixed draft window. The matched ABI37 bundle is
`build/releases/swift-df16-abi37-20261109`. Its complete manifest is retained under
`validation/bundle-manifest.json`; no old engine/new plugin mixture is used.

`python3 scripts/swift-decode-mode.py MODE` switches among df8, df16, ngram8,
ngram16 and ngram16-df16. It updates the standalone .conf, all three Swift router
templates and all seven existing generated Swift profiles. Before/after files
and the selected flags are retained in the timestamped directory. Non-mode
settings were compared structurally: context, headroom, concurrency, sampling
and image policy are preserved. Other model profiles and active router YAML
were not rewritten. The helper has a read-only `--check` option.

Validation receipts:

- `validation/config-bundle-checks.txt`: all ten router profiles preserve
  operational settings; all packaged artifacts match their manifest hashes.
- `validation/active-profile-resolved.json`: actual generated shared/cauto router
  profile resolves to the new executable with explicit DF16 flags.
- `validation/mode-checks.json`: all five standalone modes resolve to their
  presets; repeated switches remove legacy/duplicate selector flags.
- `validation/profile-tests.log`: both profile configuration tests passed.
- `validation/gpu-smoke/`: the new packaged profile served 128 output tokens with
  a prefix-cache hit, reported DFlash2 depth 15 and CPU-first false, then exited
  normally. Resource limits were bounded to the previously tested one-stream
  32K/6,272MiB-reserve fixture; this is not a new concurrency/co-residency claim.

The public router on port8000 was offline when inspected. No service was started
or restarted, and no resident KV was discarded. The saved choice applies on the
next ordinary backend start. The prior benchmark/quality findings are unchanged;
DF16 is the user's selected operating default, not a universal performance or
quality claim.
