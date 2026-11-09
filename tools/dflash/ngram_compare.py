#!/usr/bin/env python3
"""Compare matched native receipts; retain parity failures and short-run limits."""
import argparse
import json
from pathlib import Path
import statistics


def compare(baseline, cascade):
    left = {p.name: json.loads(p.read_text()) for p in baseline.glob('*-greedy-*.json')}
    right = {p.name: json.loads(p.read_text()) for p in cascade.glob('*-greedy-*.json')}
    if not left or left.keys() != right.keys():
        raise ValueError('missing or unmatched measured requests')
    groups = {}
    pairs = []
    for name in sorted(left):
        a, b = left[name], right[name]
        if not a['ok'] or not b['ok'] or a['request'] != b['request']:
            raise ValueError('failed request or different request bodies: ' + name)
        if a['prompt_sha256'] != b['prompt_sha256']:
            raise ValueError('prompt mismatch: ' + name)
        na, nb = len(a['tokens']), len(b['tokens'])
        if na != a['request']['n_predict'] or nb != b['request']['n_predict']:
            raise ValueError('early stop: ' + name)
        mismatch = next((i for i, (x, y) in enumerate(zip(a['tokens'], b['tokens'])) if x != y), None)
        counters = {k.split('{')[0]: v for k, v in b['metrics_delta'].items() if 'ngram_first_' in k}
        row = {'id': a['id'], 'baseline_generation_tps': a['generation_tps'],
               'cascade_generation_tps': b['generation_tps'],
               'baseline_client_tps': na * 1000 / a['client_total_ms'],
               'cascade_client_tps': nb * 1000 / b['client_total_ms'],
               'tokens': na, 'prompt_tokens': a['final']['timings']['prompt_n'],
               'baseline_ttft_ms': a['client_ttft_ms'], 'cascade_ttft_ms': b['client_ttft_ms'],
               'baseline_prompt_ms': a['final']['timings']['prompt_ms'],
               'cascade_prompt_ms': b['final']['timings']['prompt_ms'],
               'exact_token_parity': mismatch is None, 'first_different_token': mismatch,
               'cascade_route_counters': counters}
        pairs.append(row)
        groups.setdefault(a['id'].rsplit('-greedy-', 1)[0], []).append(row)
    report = []
    for workload, rows in groups.items():
        a = statistics.median(r['baseline_generation_tps'] for r in rows)
        b = statistics.median(r['cascade_generation_tps'] for r in rows)
        x = statistics.median(r['baseline_client_tps'] for r in rows)
        y = statistics.median(r['cascade_client_tps'] for r in rows)
        sums = {}
        for r in rows:
            for k, value in r['cascade_route_counters'].items():
                sums[k] = sums.get(k, 0) + value
        report.append({'workload': workload, 'repeats': len(rows),
                       'prompt_tokens': sorted({r['prompt_tokens'] for r in rows}),
                       'baseline_ttft_ms': statistics.median(r['baseline_ttft_ms'] for r in rows),
                       'cascade_ttft_ms': statistics.median(r['cascade_ttft_ms'] for r in rows),
                       'baseline_prompt_ms': statistics.median(r['baseline_prompt_ms'] for r in rows),
                       'cascade_prompt_ms': statistics.median(r['cascade_prompt_ms'] for r in rows),
                       'baseline_generation_tps': a, 'cascade_generation_tps': b,
                       'generation_change_percent': 100 * (b / a - 1),
                       'baseline_client_tps': x, 'cascade_client_tps': y,
                       'client_change_percent': 100 * (y / x - 1),
                       'exact_token_parity': all(r['exact_token_parity'] for r in rows),
                       'cascade_route_counters': sums})
    return {'scope': 'Matched greedy GPU screen; token caps and repeats are checked per request. No sustained or sampled qualification.',
            'all_exact_token_parity': all(r['exact_token_parity'] for r in pairs),
            'workloads': report, 'pairs': pairs}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path)
    p.add_argument('cascade', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    report = compare(a.baseline, a.cascade)
    a.out.write_text(json.dumps(report, indent=2) + '\n')
    for row in report['workloads']:
        print(row['workload'], f"{row['baseline_generation_tps']:.2f} -> {row['cascade_generation_tps']:.2f} tok/s",
              f"{row['generation_change_percent']:+.2f}%", 'parity', row['exact_token_parity'])
