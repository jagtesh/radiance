#!/usr/bin/env python3
"""Offline native/serving MXFP4 report. Never builds, runs GPUs or controls services."""
import argparse
import json
from pathlib import Path
import re
import statistics


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def jsonlines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip().startswith('{')] if path.exists() else []


def med(values):
    values = [x for x in values if x is not None]
    return statistics.median(values) if values else None


def latency(base, fused):
    return {'baseline_us_median': base, 'fused_us_median': fused,
        'latency_change_percent': (fused / base - 1) * 100 if base and fused is not None else None,
        'component_speedup_percent': (base / fused - 1) * 100 if fused and base is not None else None}


def native_report(directory):
    parsed = []
    for repeat in range(3):
        path = directory / f'mxfp4-{repeat}.jsonl'
        rows = jsonlines(path)
        parsed.append((repeat, path, rows))
    modes = sorted({r.get('mode', 'fused') for _, _, rows in parsed
                    for r in rows if r.get('kind') == 'correctness'}) or ['fused']
    if 'fused' in modes:
        modes.remove('fused')
        modes.insert(0, 'fused')
    sweep_modes = {'fused', 'fused_r8_nt0', 'fused_r4_nt1', 'fused_r4_nt0', 'fused_r2_nt1', 'fused_r2_nt0'}
    supported_modes = modes == ['fused'] or set(modes) == sweep_modes
    repeats, all_times, paired_times = [], {}, {}
    expected_combinations = 48 * len(modes)
    expected_timing_keys = {(m, scope, mode) for m in (1, 2, 4, 8)
        for scope in ('gate_up_through_quant', 'gate_up_through_down')
        for mode in ['baseline'] + modes}
    for repeat, path, rows in parsed:
        metadata = next((r for r in rows if r.get('kind') == 'metadata'), {})
        order = next((r for r in rows if r.get('kind') == 'timing_order'), {})
        correctness = [r for r in rows if r.get('kind') == 'correctness']
        by_mode = {}
        for mode in modes:
            subset = [r for r in correctness if r.get('mode', 'fused') == mode]
            combinations = sum(r.get('real_layers', 0) * r.get('patterns', 0) for r in subset)
            passed = bool({r.get('M') for r in subset} == {1, 2, 4, 8} and len(subset) == 4
                and combinations == 48 and all(r.get('q_scale_and_down_bf16_byte_parity') is True for r in subset))
            by_mode[mode] = {'combinations': combinations, 'all_48_passed': passed}
        combinations = sum(row['combinations'] for row in by_mode.values())
        parity = supported_modes and metadata.get('variant_count', len(modes)) == len(modes) and all(row['all_48_passed'] for row in by_mode.values())
        timing = [r for r in rows if r.get('kind') == 'native_mxfp4_timing']
        keys = {(r.get('M'), r.get('scope'), r.get('mode')) for r in timing}
        complete = parity and keys == expected_timing_keys and len(timing) == len(expected_timing_keys)
        repeats.append({'repeat': repeat, 'path': str(path), 'present': path.exists(),
            'complete': complete, 'metadata': metadata, 'timing_order': order,
            'parity_combinations': combinations, 'expected_parity_combinations': expected_combinations,
            'parity_by_mode': by_mode,
            'all_48_parity_combinations_passed': by_mode.get('fused', {}).get('all_48_passed', False),
            'all_expected_parity_combinations_passed': parity, 'timing_rows': len(timing)})
        per_repeat = {}
        for row in timing:
            key = (row['M'], row['scope'], row['mode'])
            all_times.setdefault(key, []).append(row['us_per_layer'])
            per_repeat[key] = row['us_per_layer']
        for m in (1, 2, 4, 8):
            for scope in ('gate_up_through_quant', 'gate_up_through_down'):
                base = per_repeat.get((m, scope, 'baseline'))
                for mode in modes:
                    candidate = per_repeat.get((m, scope, mode))
                    if base and candidate is not None:
                        paired_times.setdefault((m, scope, mode), []).append({
                            'repeat': repeat, 'fixture_order': metadata.get('fixture_order'),
                            'baseline_us': base, 'candidate_us': candidate,
                            'latency_change_percent': (candidate / base - 1) * 100})
    comparisons = []
    for m in (1, 2, 4, 8):
        for scope in ('gate_up_through_quant', 'gate_up_through_down'):
            for mode in modes:
                a, b = all_times.get((m, scope, 'baseline'), []), all_times.get((m, scope, mode), [])
                comparisons.append({'M': m, 'scope': scope, 'mode': mode,
                    'baseline_repeats': len(a), 'fused_repeats': len(b),
                    'baseline_raw_us': a, 'fused_raw_us': b,
                    'paired_repeats': paired_times.get((m, scope, mode), []),
                    **latency(med(a), med(b))})
    all_parity = all(r['all_expected_parity_combinations_passed'] for r in repeats)
    return {'complete': all(r['complete'] for r in repeats), 'modes': modes,
        'fixture_orders': [r['metadata'].get('fixture_order') for r in repeats],
        'all_three_fixture_orders_present': {r['metadata'].get('fixture_order') for r in repeats} == {0, 1, 2},
        'expected_parity_combinations_per_repeat': expected_combinations,
        'expected_total_parity_combinations': expected_combinations * 3,
        'all_expected_combinations_passed': all_parity, 'repeats': repeats,
        'all_144_combinations_passed': all(r['all_48_parity_combinations_passed'] for r in repeats),
        'all_864_combinations_passed': all_parity if len(modes) == 6 else None,
        'comparisons': comparisons,
        'scope': 'Real Qwen gate/up and down weights, actual quantization/GEMM path, synthetic BF16 activations, round-robin native AQL tapes. Shared input quantization is outside timing. Component gain/loss does not establish model throughput. Initial default-only files remain supported; sweep files require all six variants.'}


def weighted(cases):
    ok = [c for c in cases if c['summary'].get('ok')]
    tokens = sum(c['summary'].get('output_tokens', 0) for c in ok)
    seconds = sum(c['summary'].get('wall_s', 0) for c in ok)
    rows = [r for c in ok for r in c['rows'] if r.get('ok')]
    return {'cases': len(cases), 'successful_cases': len(ok), 'requests': len(rows),
        'output_tokens': tokens, 'summed_case_wall_s': seconds,
        'weighted_model_output_tps': tokens / seconds if seconds else None,
        'ttft_median_ms': med(r.get('ttft_ms') for r in rows),
        'generation_tps_median': med(r.get('timings', {}).get('predicted_per_second') for r in rows)}


def pair_requests(a, b):
    left, right = {r['index']: r for r in a['rows']}, {r['index']: r for r in b['rows']}
    ids = sorted(set(left) & set(right))
    expected = a['case'].get('requests', 4)
    differing, prompt_differing, failed = [], [], []
    for i in ids:
        if not left[i].get('ok') or not right[i].get('ok'):
            failed.append(i)
        if not left[i].get('tokens') or not right[i].get('tokens') or left[i].get('tokens') != right[i].get('tokens'):
            differing.append(i)
        if not left[i].get('prompt_sha256') or left[i].get('prompt_sha256') != right[i].get('prompt_sha256'):
            prompt_differing.append(i)
    complete = len(ids) == expected == b['case'].get('requests', 4) and len(left) == len(right) == expected
    return {'baseline': a['case']['id'], 'fused': b['case']['id'], 'matched_requests': len(ids),
        'expected_requests': expected, 'complete': complete,
        'all_exact_token_ids_equal': complete and not differing and not failed,
        'all_prompt_hashes_equal': complete and not prompt_differing,
        'different_token_indices': differing, 'different_prompt_indices': prompt_differing,
        'failed_indices': failed}


def serving_report(directory):
    groups, diagnostics, failures = {}, [], []
    for path in sorted(directory.rglob('case.json')) if directory.exists() else []:
        case = read(path, {})
        if not str(case.get('id', '')).startswith('mxfp4-'):
            continue
        folder = path.parent
        summary = read(folder / 'summary.json', {})
        rows = jsonlines(folder / 'requests.jsonl')
        log = (folder / 'server.log').read_text() if (folder / 'server.log').exists() else ''
        if case.get('diagnostic') or '--profile-ops' in case.get('flags', []):
            # Keep final repeated profile entry per declared layer/op geometry;
            # periodic cumulative tables must not be summed together.
            entries = {}
            for line in log.splitlines():
                match = re.match(r'^\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+(dev|host)\s+\S+\s+(gemm_mxfp4a8_gated)\s+(.+)', line)
                if match:
                    calls, ms, us, site, op, geometry = match.groups()
                    entries[geometry] = {'calls': int(calls), 'total_ms': float(ms), 'us_per_call': float(us), 'site': site}
            diagnostics.append({'id': case['id'], 'profiled_ops': entries,
                'fused_op_calls': sum(row['calls'] for row in entries.values()),
                'fused_op_device_dispatch_proven': bool(entries and all(row['site'] == 'dev' for row in entries.values())),
                'note': 'Profile device calls prove use; profile timing is excluded from throughput comparisons.'})
            continue
        group = case.get('comparison_group', re.sub(r'-(baseline|fused)-r\d+$', '', case['id']))
        groups.setdefault(group, []).append({'case': case, 'summary': summary, 'rows': rows})
        if not summary.get('ok'):
            failures.append(case['id'])
    result = []
    for name, cases in sorted(groups.items()):
        baseline = sorted((c for c in cases if c['case'].get('variant') == 'baseline'), key=lambda c: c['case'].get('repeat', 0))
        fused = sorted((c for c in cases if c['case'].get('variant') == 'fused'), key=lambda c: c['case'].get('repeat', 0))
        a, b = weighted(baseline), weighted(fused)
        pairs = [pair_requests(x, y) for x, y in zip(baseline, fused)]
        x, y = a['weighted_model_output_tps'], b['weighted_model_output_tps']
        result.append({'group': name, 'complete_abba': len(baseline) == len(fused) == 2 and not any(not c['summary'].get('ok') for c in cases),
            'baseline': a, 'fused': b,
            'weighted_model_tps_change_percent': (y / x - 1) * 100 if x and y is not None else None,
            'exact_token_pairs': pairs, 'all_matched_tokens_and_prompts_equal': bool(pairs) and
                all(p['all_exact_token_ids_equal'] and p['all_prompt_hashes_equal'] for p in pairs)})
    return {'groups': result, 'diagnostics': diagnostics, 'failed_cases': failures,
        'complete': bool(len(result) == 2 and all(g['complete_abba'] for g in result)),
        'scope': 'Unprofiled C1 ABBA, full configured context and 11 GiB reserve. Weighted model output TPS sums output tokens and wall times across successful cases; failures and incomplete groups remain explicitly visible.'}


def fmt(x):
    return 'pending' if x is None else f'{x:.3f}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native', type=Path, default=Path(__file__).parent / 'results/native-next')
    p.add_argument('--serving', type=Path, default=Path(__file__).parent / 'results/mxfp4')
    p.add_argument('--out', type=Path, default=Path(__file__).parent / 'results/mxfp4-analysis')
    args = p.parse_args()
    result = {'native': native_report(args.native), 'serving': serving_report(args.serving),
        'limitations': ['Prototype remains opt-in; parity/performance are reported independently.',
            'A faster or slower stage can be diluted or reversed in the full MLP and model.',
            'Three component repeats and four-request ABBA cases are exploratory, not p95 or significance evidence.',
            'Native tests use real weights with synthetic activations; full-model exact token comparison is separate.',
            'Profiled serving diagnostics are excluded from weighted model TPS.']}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'measurements.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# MXFP4 fusion measurements', '',
        f"Native complete: {result['native']['complete']}. Expected parity combinations: {result['native']['expected_total_parity_combinations']}; all passed: {result['native']['all_expected_combinations_passed']}. Serving ABBA complete: {result['serving']['complete']}.", '',
        '| M | Native scope | Mode | Baseline median μs/layer | Fused median μs/layer | Latency change % |', '|---:|---|---|---:|---:|---:|']
    for row in result['native']['comparisons']:
        lines.append(f"| {row['M']} | {row['scope']} | {row['mode']} | {fmt(row['baseline_us_median'])} | {fmt(row['fused_us_median'])} | {fmt(row['latency_change_percent'])} |")
    lines += ['', 'Negative native latency change means faster; positive means slower. Input quantization is shared and outside timed regions.', '',
        '| Serving group | Baseline weighted tok/s | Fused weighted tok/s | Model TPS change % | Exact matched tokens/prompts |', '|---|---:|---:|---:|---|']
    for row in result['serving']['groups']:
        lines.append(f"| {row['group']} | {fmt(row['baseline']['weighted_model_output_tps'])} | {fmt(row['fused']['weighted_model_output_tps'])} | {fmt(row['weighted_model_tps_change_percent'])} | {row['all_matched_tokens_and_prompts_equal']} |")
    lines += ['', 'Missing data stays pending. Failed or incomplete parity/ABBA results must not be presented as a successful optimization.', '', '## Limits', ''] + ['- ' + note for note in result['limitations']]
    (args.out / 'README.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'native_complete': result['native']['complete'], 'expected_parity_combinations': result['native']['expected_total_parity_combinations'], 'all_expected_parity_passed': result['native']['all_expected_combinations_passed'], 'serving_complete': result['serving']['complete']}))

if __name__ == '__main__':
    main()
