#!/usr/bin/env python3
"""Tabulate cached-prefix decode screens without conflating prefill or natural stops."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics


def summarize(runs):
    groups = defaultdict(list)
    pairs = defaultdict(dict)
    for label, directory in runs:
        manifest = json.loads((directory / 'manifest.json').read_text())
        expected = {(p['id'], m['name'], r, profile['name'])
                    for p in manifest['prompts'] for m in manifest['sampling']
                    for r in range(manifest['repeats'])
                    for profile in manifest.get('decode_profiles', [{'name': 'default'}])}
        seen = set()
        for path in directory.glob('*-greedy-*.json'):
            sample = json.loads(path.read_text())
            if not sample['ok']:
                raise ValueError(f'failed sample: {path}')
            profile = sample.get('profile', 'default')
            stem = sample['id']
            if 'decode_profiles' in manifest:
                stem = stem.removeprefix(profile + '-')
            workload = stem.rsplit('-greedy-', 1)[0]
            key = (workload, sample['sampling'], sample['repeat'], profile)
            if key in seen:
                raise ValueError(f'duplicate sample: {path}')
            seen.add(key)
            timing = sample['final']['timings']
            cached = timing.get('cache_n', 0)
            if manifest.get('require_cache_hit') and cached <= 0:
                raise ValueError(f'missing cache hit: {path}')
            count = len(sample['tokens'])
            if count != timing['predicted_n']:
                raise ValueError(f'wrong token count: {path}')
            cap = sample['request']['n_predict']
            if cap > 0 and count != cap:
                raise ValueError(f'short fixed-length screen: {path}')
            name = label if profile == 'default' else profile
            total_prompt = timing['prompt_n'] + cached
            row = {'profile': name, 'workload': workload, 'repeat': sample['repeat'],
                   'decode_tps': sample['generation_tps'], 'output_tokens': count,
                   'prompt_tokens': total_prompt, 'cached_tokens': cached,
                   'prefill_ms': timing['prompt_ms'], 'ttft_ms': sample['client_ttft_ms'],
                   'stop': sample['final']['stop_type']}
            counters = {k.split('{')[0]: v for k, v in sample['metrics_delta'].items()}
            cpu = counters.get('radiance:ngram_first_accepted_total', 0)
            accepted = counters.get('radiance:draft_accepted_total', 0)
            if not 0 <= cpu <= accepted <= count:
                raise ValueError(f'invalid route accounting: {path}')
            row['cpu_accepted_tokens'] = cpu
            row['dflash_accepted_tokens'] = accepted - cpu
            row['direct_target_tokens'] = count - accepted
            intervals = [v for v in sample.get('intervals', [])
                         if v['from_token'] > 0 and not v.get('partial', False)]
            row['full_decode_interval_tps'] = [v['tps'] for v in intervals]
            # Preserve original metric names with the measured route counts.
            row['route_counters'] = {k: v for k, v in counters.items() if 'ngram_first_' in k}
            groups[(name, workload)].append(row)
            pairs[(workload, sample['sampling'], sample['repeat'], sample['prompt_sha256'])][name] = sample['tokens']
        if seen != expected:
            raise ValueError(f'incomplete run {directory}: missing {expected-seen}, extra {seen-expected}')
    table = []
    for (profile, workload), rows in sorted(groups.items()):
        rates = [r['decode_tps'] for r in rows]
        table.append({'profile': profile, 'workload': workload, 'repeats': len(rows),
                      'median_tps': statistics.median(rates), 'min_tps': min(rates), 'max_tps': max(rates),
                      'cached_tokens': sorted({r['cached_tokens'] for r in rows}),
                      'prompt_tokens': sorted({r['prompt_tokens'] for r in rows}),
                      'output_tokens': sorted({r['output_tokens'] for r in rows}),
                      'stops': sorted({r['stop'] for r in rows}),
                      'median_prefill_ms': statistics.median(r['prefill_ms'] for r in rows),
                      'median_ttft_ms': statistics.median(r['ttft_ms'] for r in rows),
                      'route_counters': {k: sum(r['route_counters'].get(k, 0) for r in rows)
                                         for k in {k for r in rows for k in r['route_counters']}}})
    for row in table:
        counters = row['route_counters']
        cpu = counters.get('radiance:ngram_first_accepted_total', 0)
        source_rows = groups[row['profile'], row['workload']]
        total = sum(r['output_tokens'] for r in source_rows)
        selected = counters.get('radiance:ngram_first_selected_total', 0)
        neural = counters.get('radiance:ngram_first_gpu_rows_total', 0)
        row['cpu_accepted_output_percent'] = 100*cpu/total
        row['dflash_accepted_output_percent'] = 100*sum(r['dflash_accepted_tokens'] for r in source_rows)/total
        row['direct_target_output_percent'] = 100*sum(r['direct_target_tokens'] for r in source_rows)/total
        row['dflash_query_round_percent'] = 100*neural/(selected+neural) if selected+neural else None
        intervals = [v for r in source_rows for v in r['full_decode_interval_tps']]
        row['minimum_full_decode_interval_tps'] = min(intervals) if intervals else None
        row['median_full_decode_interval_tps'] = statistics.median(intervals) if intervals else None
        row['last_full_decode_interval_tps'] = [r['full_decode_interval_tps'][-1]
                                               for r in source_rows if r['full_decode_interval_tps']]
        row['interval_scope'] = 'Burst-aligned client arrival rates near 512 tokens; prefill interval and partial tails excluded.'
    medians = {(r['profile'], r['workload']): r['median_tps'] for r in table}
    workloads = {r['workload'] for r in table}
    scores = {}
    for profile in sorted({r['profile'] for r in table}):
        if all((profile, w) in medians and ('df8', w) in medians for w in workloads):
            ratios = [medians[profile, w] / medians['df8', w] for w in workloads]
            scores[profile] = {'geomean_change_percent': 100*(math.prod(ratios)**(1/len(ratios))-1),
                               'worst_workload_change_percent': 100*(min(ratios)-1)}
    parity = []
    for key, outputs in sorted(pairs.items()):
        if 'df8' not in outputs:
            continue
        for name, tokens in outputs.items():
            a = outputs['df8']
            different = next((i for i, (x, y) in enumerate(zip(a, tokens)) if x != y),
                             min(len(a), len(tokens)) if len(a) != len(tokens) else None)
            parity.append({'workload': key[0], 'repeat': key[2], 'profile': name,
                           'exact': different is None, 'first_difference': different})
    return {'scope': 'Committed decode rates; cached prefill recorded separately. Fixed-cap screening is not sustained qualification.',
            'table': table, 'scores_vs_df8': scores, 'parity_vs_df8': parity}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', action='append', required=True, metavar='LABEL=MEASUREMENTS')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    report = summarize([(s.split('=', 1)[0], Path(s.split('=', 1)[1])) for s in args.run])
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print('| Profile | Workload | Decode tok/s (median) | Range | Cached tokens |')
    print('|---|---|---:|---:|---:|')
    for row in report['table']:
        print(f"| {row['profile']} | {row['workload']} | {row['median_tps']:.2f} | "
              f"{row['min_tps']:.2f}–{row['max_tps']:.2f} | {row['cached_tokens']} |")
    print(json.dumps(report['scores_vs_df8'], indent=2))
