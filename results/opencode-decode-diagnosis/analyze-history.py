"""Read router numeric history; export no prompts, headers or request bodies."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
c = sqlite3.connect(f'file:{ROOT}/build/llama-swap/state.sqlite?mode=ro', uri=True)
c.row_factory = sqlite3.Row
rows = [dict(r) for r in c.execute('''select id, ts_created, model_id,
    input_tokens, output_tokens, cache_tokens, draft_tokens, draft_acc_tokens,
    tokens_per_second, duration_ms, resp_status_code from activity
    where ts_created >= strftime('%s','2026-11-09 21:35:00') and id <= 2997 order by id''')]
for r in rows:
    r['finished_utc'] = datetime.fromtimestamp(r['ts_created'], timezone.utc).isoformat()
    r['context_tokens'] = r['input_tokens'] + max(0, r['cache_tokens'])
    depth = 15 if r['model_id'] == 'radiance-swift' else 7
    r['draft_depth'] = depth
    proposed = r['draft_tokens']
    rounds = proposed / depth if proposed > 0 else 0
    r['rounds_from_proposals'] = rounds
    r['acceptance_fraction'] = r['draft_acc_tokens']/proposed if proposed > 0 else None
    r['output_tokens_per_round'] = (r['output_tokens']-1)/rounds if rounds else None
    r['estimated_round_ms'] = (1000 * r['output_tokens_per_round']/r['tokens_per_second']
                               if rounds and r['tokens_per_second'] > 0 else None)
    start = r['ts_created'] - r['duration_ms']/1000
    # Finish timestamps have one-second resolution: ignore overlaps <=1s.
    r['overlapping_request_ids_gt_1s'] = [s['id'] for s in rows if s['id'] != r['id']
        and s['resp_status_code'] == r['resp_status_code'] == 200
        and min(r['ts_created'], s['ts_created']) - max(start,
            s['ts_created'] - s['duration_ms']/1000) > 1]
(OUT/'request-history.json').write_text(json.dumps(rows, indent=2)+'\n')
with (OUT/'request-history.csv').open('w') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

summary = []
for model in ('radiance-qwen-amd', 'radiance-swift'):
    group = [r for r in rows if r['model_id'] == model and r['resp_status_code'] == 200
             and r['tokens_per_second'] > 0]
    if not group:
        continue
    decode_s = sum((r['output_tokens']-1)/r['tokens_per_second'] for r in group)
    tokens = sum(r['output_tokens']-1 for r in group)
    rounds = sum(r['rounds_from_proposals'] for r in group)
    summary.append(dict(model=model, requests=len(group),
        context_min=min(r['context_tokens'] for r in group), context_max=max(r['context_tokens'] for r in group),
        decode_tps_min=min(r['tokens_per_second'] for r in group),
        decode_tps_max=max(r['tokens_per_second'] for r in group),
        decode_tps_median=statistics.median(r['tokens_per_second'] for r in group),
        weighted_decode_tps=tokens/decode_s, summed_decode_s=decode_s,
        acceptance_fraction=sum(r['draft_acc_tokens'] for r in group)/sum(r['draft_tokens'] for r in group),
        estimated_round_ms=1000*decode_s/rounds,
        tokens_per_round=tokens/rounds,
        requests_overlapping_gt_1s=sum(bool(r['overlapping_request_ids_gt_1s']) for r in group)))
bench = []
for name in ('code-cache', 'reason-schedule', 'copy-json', 'copy-code'):
    j = json.loads((ROOT/f'results/ngram-first/decode-profiles/confirm-df16/measurements/{name}-greedy-0.json').read_text())
    t = j['final']['timings']
    m = {k.split('{')[0]: v for k,v in j['metrics_delta'].items()}
    rounds = m['radiance:engine_steps_decode_total']
    bench.append(dict(workload=name, context_tokens=t['cache_n']+t['prompt_n'],
        decode_tps=t['predicted_per_second'], acceptance_fraction=t['draft_n_accepted']/t['draft_n'],
        tokens_per_round=(t['predicted_n']-1)/rounds,
        round_ms=1000*m['radiance:engine_step_seconds_decode_total']/rounds))
report = dict(groups=summary, earlier_greedy_df16=bench,
    caveats=['Context includes cached tokens; router input_tokens is uncached prompt_n.',
             'Historical client identity and sampling are unavailable: captureBuffer is zero.',
             'Round estimates divide proposal count by configured depth; clipping and termination can affect tails.',
             'Request overlap includes prefill and queue time, not proof of simultaneous GPU decode.',
             'Cross-model and cross-workload rows are observational, not controlled A/B tests.'])
(OUT/'history-summary.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
