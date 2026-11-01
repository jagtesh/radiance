#!/usr/bin/env python3
"""Summarize paired sampling runs, excluding prefill from interval statistics."""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('results', type=Path)
a = p.parse_args()
groups = defaultdict(list)
for f in a.results.glob('*.json'):
    x = json.loads(f.read_text())
    if 'generation_tps' in x and 'metrics_delta' in x:
        groups[x['category'], x['sampling']].append(x)
report = {'groups': [], 'scope': 'Fixed prompts; capped outputs are throughput evidence, not completed-answer quality. Intervals exclude the first prefill-containing interval.'}
for (category, sampling), samples in sorted(groups.items()):
    def metric(x, name):
        return sum(v for k, v in x['metrics_delta'].items() if k.split('{')[0] == name)
    tps = [x['generation_tps'] for x in samples]
    intervals = [v['tps'] for x in samples for v in x['intervals'] if v['from_token'] > 0]
    drafted = sum(metric(x, 'radiance:draft_tokens_total') for x in samples)
    accepted = sum(metric(x, 'radiance:draft_accepted_total') for x in samples)
    steps = sum(metric(x, 'radiance:engine_steps_decode_total') for x in samples)
    seconds = sum(metric(x, 'radiance:engine_step_seconds_decode_total') for x in samples)
    tokens = sum(metric(x, 'radiance:decode_tokens_total') for x in samples)
    completions = [metric(x, 'vllm:request_success_total') for x in samples]
    report['groups'].append(dict(category=category, sampling=sampling, count=len(samples),
        median_tps=statistics.median(tps), min_tps=min(tps), max_tps=max(tps),
        interval_min_tps=min(intervals) if intervals else None,
        intervals_below_100=sum(t < 100 for t in intervals), interval_count=len(intervals),
        acceptance=accepted/drafted if drafted else None,
        tokens_per_round=tokens/steps if steps else None,
        round_ms=seconds*1000/steps if steps else None,
        early_stops=sum(x['early_stop'] for x in samples),
        success_count_deltas=completions,
        samples=[dict(id=x['id'], tps=x['generation_tps'], output_tokens=len(x['tokens'])) for x in samples]))
(a.results/'sampling-comparison.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
