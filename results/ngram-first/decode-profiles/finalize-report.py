"""Regenerate the result narrative from completed native receipts and frozen review."""
from pathlib import Path
import hashlib,json,re
root=Path(__file__).resolve().parent
screen=json.loads((root/'screen-summary.json').read_text())
confirm=json.loads((root/'confirm-summary.json').read_text())
review=(root/'quality-review-blind.md').read_text()
review_sha=hashlib.sha256((root/'quality-review-blind.md').read_bytes()).hexdigest()
assert review_sha=='9390cd83e2f4f05d99c2c0bb8eeb57f809b1e06c924ca4efa51eb782fcdab07a'
mapping=json.loads((root/'quality-mode-map.json').read_text());quality=[]
for line in review.splitlines():
 match=re.match(r'\| (10[1-6]):.*?\| ([AB]), limited \| (.*?) \| (.*?) \|$',line)
 if match:
  case,letter,material,assessment=match.groups();m=mapping['case'+case]
  quality.append({'case':case,'task':m['task'],'preferred_mode':m[letter],
                  'preference':'limited','materiality':material,'assessment':assessment})
assert len(quality)==6
(root/'quality-summary.json').write_text(json.dumps({'frozen_review_sha256':review_sha,
 'scope':'Six blinded pair comparisons of complete natural-EOS answers. Shared checks rerun by coordinator; all candidates retain correctness defects. No distributional equivalence claim.',
 'cases':quality,'own_suite_results':{'baseline':{'passed':21,'failed':11},'ngram16':{'passed':18,'failed':1},'df16':{'passed':7,'failed':9},'ngram16-df16':{'passed':9,'failed':6}},
 'own_suite_limit':'Each continuation wrote different tests, including defective tests. These counts are not a common quality score.'},indent=2)+'\n')
labels={'df8':'Trained DF8','df16':'Neural DF16 (experimental)',
        'ngram16':'CPU16 + trained DF8','ngram16-df16':'CPU16 + neural DF16',
        'df8-serialized':'DF8 serialized control','df16-serialized':'DF16 serialized control','ngram8':'CPU8 + trained DF8'}
work=['code-cache','reason-schedule','copy-json','copy-code']
def table(report,profiles):
 rows={(r['profile'],r['workload']):r for r in report['table']}
 lines=['| Profile | Coding | Reasoning | JSON copy | Source copy |','|---|---:|---:|---:|---:|']
 for p in profiles:lines.append('| '+labels[p]+' | '+' | '.join(f"{rows[p,w]['median_tps']:.2f}" for w in work)+' |')
 return lines
lines=['# Decode profile experiments','',
 'Complete: 84 short-screen requests and 16 longer-context confirmations. Every measured request had a verified prefix-cache hit. All eight successful isolated server processes exited normally. Production defaults are unchanged. The rejected 32-row smoke is preserved separately.','',
 '## Short screen: approximately 5K input, 512 output','',
 'Decode-only median tok/s across three greedy repetitions per task. Full repeat ranges, cache counts and parity are in `screen-summary.json`. The profile order rotates within resident cascade groups; distinct neural graphs warm their own caches. This is a four-task fixture, half copying, not a representative estimate for arbitrary workloads.','']
lines+=table(screen,['df8','df16','df8-serialized','df16-serialized','ngram8','ngram16','ngram16-df16'])
lines+=['','The combined profile led this screen (30.23% geometric mean over DF8), followed by neural DF16 (27.50%) and CPU16/trained DF8 (26.03%). CPU8 is inferior to CPU16 on coding and copying, with reasoning tied within variation, and was not repeated in confirmation. Serialized controls expose pipeline/history overhead; they are not additional proposed defaults.','',
 '## Confirmation: approximately 10K input, no user output cap','',
 'One continuation per mode/task, `n_predict=-1`, EOS enabled, server context 32,768. Rates below average the entire decode phase, excluding prefill. This is sustained-duration evidence, not another three-repeat estimate. Code/reason outputs differ across modes, so those rates do not compare identical continuations. Both copy token sequences match the trained baseline exactly in every tested mode.','']
lines+=table(confirm,['df8','df16','ngram16','ngram16-df16'])
lines+=['','Coding/reasoning output lengths (all natural EOS):','']
for p,directory,prefix in [('df8','baseline',''),('df16','df16',''),('ngram16','ngram16','ngram16-'),('ngram16-df16','cascade-df16','ngram16-df16-')]:
 counts=[]
 for w in work[:2]:
  s=json.loads((root/f'confirm-{directory}/measurements/{prefix}{w}-greedy-0.json').read_text());assert s['final']['stop_type']=='eos';counts.append(len(s['tokens']))
 lines.append(f"- {labels[p]}: {counts[0]:,} / {counts[1]:,} tokens.")
lines+=['','JSON/source copying reached the context limit at 22,781 / 22,879 output tokens in every mode. The literal reference prefixes match, but the model continued beyond the requested two copies. These are valid sustained-speed comparisons of identical token streams; they are not completed-copy quality successes. `quality-copy-check.json` records excess output.','',
 'CPU16/trained DF8 retains roughly 77% higher JSON-copy speed and 57% higher source-copy speed than baseline, with coding/reasoning roughly 2.5% slower. The combined profile brings virtually no additional long-copy gain and is slower on code/reasoning. Neural DF16 improves reasoning speed here, but its answers are different and the quality reviewer preferred the baseline reasoning answer. No universal speed/quality winner is established.','',
 '## Sustained intervals','',
 'Minimum completed nominal 512-token decode interval, client burst-arrival tok/s. The first interval (prefill) and partial tails are excluded. These are not isolated GPU timings; actual burst-aligned spans vary slightly. Full interval distributions and last intervals remain in `confirm-summary.json` and the raw receipts.','',
 '| Profile | Coding | Reasoning | JSON copy | Source copy |','|---|---:|---:|---:|---:|']
rows={(r['profile'],r['workload']):r for r in confirm['table']}
for p in ['df8','df16','ngram16','ngram16-df16']:
 lines.append('| '+labels[p]+' | '+' | '.join(f"{rows[p,w]['minimum_full_decode_interval_tps']:.2f}" for w in work)+' |')
lines+=['','## Long-run routing shares','',
 '| Profile / task | CPU accepted output | DFlash accepted output | Direct target output | Rounds using DFlash query |','|---|---:|---:|---:|---:|']
for p in ['ngram16','ngram16-df16']:
 for w in work:
  r=rows[p,w];lines.append('| '+labels[p]+' / '+w+' | '+' | '.join(f"{r[k]:.2f}%" for k in ['cpu_accepted_output_percent','dflash_accepted_output_percent','direct_target_output_percent','dflash_query_round_percent'])+' |')
lines+=['','Direct target output includes anchor/correction/bonus tokens. Every proposal is target-verified. DFlash2 context maintenance still runs on CPU-selected rounds; the query-round share is not DFlash2\'s GPU-time share. Prefix hits are partial: its unsnapshotted context window requires a 2,048-token refill. Long-run cache hits were 6,144 or 7,168 tokens; their prefill time is recorded separately.','',
 '## Independent quality review','',
 f'Frozen blind report: `quality-review-blind.md`, SHA256 `{review_sha}`. The reviewer did not inspect modes, performance or receipts. Mapping and pair-local results are in `quality-mode-map.json` and `quality-summary.json`.','',
 '| Comparison against trained DF8 | Coding preference | Reasoning preference |','|---|---|---|',
 '| CPU16 + trained DF8 | CPU16, limited | Baseline, limited |',
 '| Neural DF16 | Baseline, limited | Baseline, limited |',
 '| CPU16 + neural DF16 | CPU16/neural16, limited | Baseline, limited |','',
 'All six differences are material, with opposing defects. Every generated cache implementation and scheduling derivation retains correctness defects. Shared executable checks demonstrate cancellation/admission failures, deadlock, replacement corruption, retention/cleanup defects or invalid schedules depending on the variant. The coordinator independently reran all eight shared-check scripts successfully; success here means reproducing the documented defects, not passing the generated code. Generated self-test counts are preserved but differ in coverage and contain faulty tests, so they are not a common quality score.','',
 '## Implementation, limits and validation','',
 '- `--draft-ngram-first on --draft-ngram-max 15 --num-speculative-tokens 7` preserves the trained eight-row neural query while allocating sixteen target rows. Completions/chat request `draft_ngram_tokens` selects inherited, neural-only (0), or a CPU limit within startup capacity. Invalid limits are rejected.',
 '- Block-head depth can be below target capacity; serial depth still must match. No ABI layout/version change. Wider-history Qwen profiles use separate GDN convolution/recurrent paths because the fused preload only stores eight history tokens.',
 '- Thirty-two-row CPU verification produced malformed JSON in `smoke-02`. Native GDN replay factors overlap their sixteen-token marker and overflow the second state slot at that width. Qwen35 now refuses capacity above fifteen drafts before serving. `smoke-01` preserves the earlier fused-GDN rejection; neither failed candidate enters the valid medians.',
 '- Config, builder, scheduler, server and architecture host suites passed. The screen/confirmation summarizer validates all expected requests, token counts and cache hits. GPU measurements use the real serving pipeline and retain model, executable, plugin, runner and source pins in each `launch.json`.',
 '- Fixed-seed greedy token parity fails on code/reasoning across experimental modes. Different target row shapes and execution paths can change numerical results; no lossless-quality claim is made. All performance profiles remain opt-in.',
 '- No production service was restarted. Only isolated benchmark children were launched; cleanup and remote/rebase receipts are retained separately.','',
 'Reproduction manifests: `tools/dflash/decode-screen*.json`, `decode-confirm*.json` and `profiles/decode-*.json`; launch with `tools/dflash/launch.py` and `build/rebased-gpu/bin/rad-dflash-bench`. The source/request hashes and full outputs are in each run. Use `decode_profile_summary.py --run LABEL=MEASUREMENTS ... --out REPORT.json` to regenerate tables, `quality-copy-check.py` for task-length checks and `quality-shared-checks/README.md` for shared counterexamples. Original request, settings and design rationale: `docs/DECODE_PROFILE_EXPERIMENTS.md`.']
lines[1:1]=['', 'After these benchmarks, the user selected neural DF16 as the saved Swift default. See [mode switching](../../../docs/SWIFT_DECODE_MODES.md). Statements below about unchanged defaults describe the benchmark phase.']
(root/'README.md').write_text('\n'.join(lines)+'\n')

# Preserve the post-benchmark remote/cleanup receipt paragraph on regeneration.
if (root/"validation/rebase.json").exists():
    j=json.loads((root/"validation/rebase.json").read_text())
    with (root/"README.md").open("a") as f:
        f.write("\nPost-benchmark fetch/rebase check: main contains latest remote `"+j["upstream_sha"]+"`; rebase was a no-op. Cleanup and remote receipts: `validation/cleanup.json`, `validation/rebase.json`.\n")
