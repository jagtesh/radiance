#!/usr/bin/env python3
"""Offline experiment-design audit; never starts servers or touches GPU/services."""
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'


def read(path):
    return json.loads(path.read_text())


def rows(case):
    records = {}
    for line in (RESULTS / case / 'requests.jsonl').read_text().splitlines():
        row = json.loads(line)
        records[row['index']] = row
    return [r for _, r in sorted(records.items()) if r.get('ok')]


def median(values):
    return statistics.median(values) if values else None


def phase(case):
    before = read(RESULTS / case / 'stats-before.json')
    after = read(RESULTS / case / 'stats-after.json')
    delta = {k: after.get(k, 0) - before.get(k, 0) for k in (
        'steps', 'steps_prefill', 'steps_decode', 'steps_mixed',
        'step_ns', 'step_ns_decode', 'rows_unspec')}
    delta['pure_decode_step_time_share'] = delta['step_ns_decode'] / delta['step_ns']
    delta['pure_decode_step_mean_ms'] = (delta['step_ns_decode'] / delta['steps_decode'] / 1e6
                                           if delta['steps_decode'] else None)
    delta['scope'] = ('Scheduler wall-time counters, not device kernel durations. Mixed steps '
                      'include both prefill and decode; non-pure-decode time is not all prefill.')
    return delta


def main():
    audit = {'scope': 'Reanalysis of retained measurements only; no new benchmark results.',
             'prefix': {}, 'phase_mix': {}, 'verification_by_kind': {}, 'sampling': {},
             'shared_matched_subset': {}}
    prefix_cases = ['experiments/prefix-reuse-baseline', 'experiments/prefix-reuse-no-refill']
    for case in prefix_cases:
        warm = [r for r in rows(case) if r['timings'].get('cache_n', 0) > 0]
        audit['prefix'][case] = {
            'warm_requests': len(warm),
            'ttft_median_ms': median([r['ttft_ms'] for r in warm]),
            'generation_median_ms': median([r['timings']['predicted_ms'] for r in warm]),
            'request_median_ms': median([r['elapsed_s'] * 1000 for r in warm]),
            'cache_tokens': sorted({r['timings']['cache_n'] for r in warm}),
            'computed_prompt_tokens': sorted({r['timings']['prompt_n'] for r in warm}),
            'generation_tokens': sorted({r['timings']['predicted_n'] for r in warm})}
    base, variant = [audit['prefix'][c] for c in prefix_cases]
    saved = base['ttft_median_ms'] - variant['ttft_median_ms']
    cost_per_token = (variant['generation_median_ms'] - base['generation_median_ms']) / 128
    audit['prefix']['interpretation'] = {
        'warm_ttft_saved_ms': saved,
        'warm_ttft_reduction_percent': 100 * saved / base['ttft_median_ms'],
        'linearized_output_token_crossover': saved / cost_per_token,
        'crossover_warning': 'Arithmetic extrapolation from128-token runs; not a measured short-output result.',
        'snapshot_optimistic_request_ms': variant['ttft_median_ms'] + base['generation_median_ms'],
        'snapshot_warning': 'Unmeasured counterfactual; assumes baseline DFlash speed plus variant TTFT, excludes restore overhead and unresolved output differences.'}
    for case in ['config/dedicated-baseline', 'experiments/long-baseline',
                 'experiments/long32k-baseline', 'experiments/mixed-prefill-baseline',
                 'experiments/verify-c8-d7', 'experiments/verify-c8-d3']:
        audit['phase_mix'][case] = phase(case)
    for concurrency in (1, 4, 8):
        for depth in (0, 1, 3, 7):
            case = f'experiments/verify-c{concurrency}-d{depth}'
            record = {}
            data = rows(case)
            for kind in sorted({r['kind'] for r in data}):
                selected = [r for r in data if r['kind'] == kind]
                proposed = sum(r['timings'].get('draft_n', 0) for r in selected)
                accepted = sum(r['timings'].get('draft_n_accepted', 0) for r in selected)
                record[kind] = {'requests': len(selected), 'draft_tokens': proposed,
                    'accepted_draft_tokens': accepted,
                    'accepted_fraction': accepted / proposed if proposed else None,
                    'generation_median_ms': median([r['timings']['predicted_ms'] for r in selected])}
            audit['verification_by_kind'][case] = record
    for case in ['experiments/grammar-baseline', 'experiments/grammar-fused']:
        data = rows(case)
        proposed = sum(r['timings']['draft_n'] for r in data)
        accepted = sum(r['timings']['draft_n_accepted'] for r in data)
        audit['sampling'][case] = {
            'requests': len(data), 'generated_tokens': sum(r['timings']['predicted_n'] for r in data),
            'accepted_draft_fraction': accepted / proposed,
            'json_valid': sum(r.get('json_valid') is True for r in data),
            'warning': 'Valid JSON does not verify schema conformance. No retained dispatch trace proves optional kernel invocation.'}
    active_path = RESULTS / 'shared-active/radiance-active/llm-requests.jsonl'
    idle_path = RESULTS / 'shared-active/llm-only-reference/llm-requests.jsonl'
    if active_path.exists() and idle_path.exists():
        active = {r['index']: r for r in map(json.loads, active_path.read_text().splitlines())}
        idle = {r['index']: r for r in map(json.loads, idle_path.read_text().splitlines())}
        indices = sorted(i for i in active.keys() & idle.keys()
                         if active[i].get('ok') and idle[i].get('ok') and
                         active[i]['prompt_sha256'] == idle[i]['prompt_sha256'])
        subset = {'matched_requests': len(indices), 'note': 'Same indices/prompts; sequential elapsed sums exclude HTTP gaps and are not full-phase throughput.'}
        for name, records in [('active', active), ('idle', idle)]:
            selected = [records[i] for i in indices]
            seconds = sum(r['elapsed_s'] for r in selected)
            tokens = sum(r['timings']['predicted_n'] for r in selected)
            subset[name] = {'sum_request_elapsed_s': seconds,
                'output_tokens_per_request_second': tokens / seconds,
                'ttft_median_ms': median([r['ttft_ms'] for r in selected])}
        subset['equal_token_arrays'] = sum(active[i]['tokens'] == idle[i]['tokens'] for i in indices)
        audit['shared_matched_subset'] = subset
    out = RESULTS / 'audit'
    out.mkdir(exist_ok=True)
    (out / 'reanalysis.json').write_text(json.dumps(audit, indent=2) + '\n')
    print('Saved offline reanalysis to', out / 'reanalysis.json')


if __name__ == '__main__':
    main()
