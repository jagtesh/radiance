# Radiance limits and configuration audit — 2026-11-10

The detailed table is [inventory.html](inventory.html), with search and scope/category/confidence filters. It contains **273,266 source observations across 2,580 files and 1,003,186 source lines**. This is a broad inventory, **not a claim that 273,266 arbitrary limits exist**: many entries are math constants, structural dimensions, safety guards, test fixtures or benchmark configurations.

For reviewed explanations, start with the [engine limits table](../../docs/ENGINE_LIMITS_AUDIT.md) and [pipeline limits table](../../docs/PIPELINE_LIMITS_AUDIT.md). Those tables distinguish operator policy, client request contracts, resource safety, model/kernel structure, and optimization bounds. Their recorded pre-change deployment values must be read alongside the parent task's final live verification.

| Artifact | What it contains |
|---|---|
| [Searchable HTML table](inventory.html) | All rows; columns: where/line, setting, value/expression, category, confidence, scope, details |
| [CSV table, gzip](inventory.csv.gz) | Identical rows for spreadsheets/scripts; decompress first |
| [JSON inventory, gzip](inventory.json.gz) | Identical rows as objects for programmatic queries |
| [Coverage manifest](coverage.json) | Every scanned file, SHA-256, line/row count, extraction method and scope |
| [Summary](summary.json) | Counts, source base commit, modified paths, selectors and caveats |
| [Generator](../../scripts/audit-limits.py) | Reproduce without reading live requests or running/restarting any service |

The HTML file is standalone and needs a browser with JavaScript `DecompressionStream` support to unpack its embedded table. It makes no network requests. CSV/JSON provide a browser-independent alternative. Values are source declarations, not evidence that an inactive profile is selected or that a running service loaded a staged edit.

## Coverage and confidence

Included: tracked and nonignored untracked source/config files under `abi`, `arch`, `core`, all owned `lib*` roots, `plugin`, `inference_service`, `mcp_adapter`, `integrations`, `scripts`, `tools`, `deploy`, `cmake`, `docker`, `data`, `experiments`, `tests`; selected root build files; ignored `build/llama-swap` active/saved selectors and mode profiles; and local router Go source selected by `build/llama-swap-next/receipt.json`. Tests, selftests and experiments have separate scope labels. The receipt-selected router source is not proof of the running executable hash.

Excluded: vendor/submodule internals, downloaded model weights and metadata/templates, binary kernel registries, calibration payloads, test fixture data, evaluation corpora, captured results/logs/outputs, recovered binary-symbol evidence, other ignored build/release files, and current remote OpenCode settings. A source-format allowlist and 8 MiB per-file guard apply; oversized source lines are marked, not silently expanded. Exact selectors and exclusions are in the generator and coverage summary. User prompts and credentials are not needed for this audit.

Confidence labels:

- **Parsed declaration:** JSON scalar/command argument, engine CLI declaration or Python argparse field. This establishes the literal/expression in source, not its live effect. Configured CLI options are also presented by name instead of only array index.
- **Lexical declaration:** YAML/key=value/recipe text; no YAML alias/merge, shell/environment/template or expression evaluation. Repeated JSON keys/array line locations are best effort.
- **Machine candidate:** numeric default, macro, guard, range, allocation, assignment or CLI reference. Semantic review is required to distinguish a limit from arithmetic, a sentinel or a fixture.

Source candidates mask arbitrary string literals; secret-related lines/values and prompt/content strings are redacted. This preserves numeric token budgets while avoiding credential/prompt export. Computed/multiline defaults, dynamically loaded plugins, model chat templates, systemd overrides and external client limits can impose additional bounds. **No finite static scan can honestly establish semantic exhaustiveness across those external sources.** The reviewed tables and machine inventory make the inspected coverage explicit rather than treating every number as a production restriction.

## Reproduce or query

```sh
python3 scripts/audit-limits.py
# Optional progress listing (paths only):
python3 scripts/audit-limits.py --verbose
# Decompress for a spreadsheet or text search:
gzip -dc results/limits-audit-20261110/inventory.csv.gz > /tmp/radiance-limits.csv
```

Each scanned-file hash identifies the actual working-tree snapshot. `source_commit` is the base commit; `working_tree_modified_paths` records tracked edits present during the scan, so it must not be mistaken for a clean committed snapshot.
