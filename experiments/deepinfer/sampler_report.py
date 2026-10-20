#!/usr/bin/env python3
"""Offline final sampler report. Reads saved files; never starts services or GPU work."""
import argparse
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text())

def rows(path):
    result = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
                result[row['index']] = row
            except (ValueError, KeyError):
                pass
    return result

def median(values):
    values = [x for x in values if isinstance(x, (int, float))]
    return statistics.median(values) if values else None

def fmt(value):
    return f'{value:.3f}' if isinstance(value, (int, float)) else '—'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=HERE / 'results/sampler-promotion-final')
    parser.add_argument('--native', type=Path, default=HERE / 'results/sampler-native-selection')
    args = parser.parse_args()
    root = args.results.resolve()
    cases = {}
    for path in sorted(root.glob('*/summary.json')):
        directory = path.parent
        case = read(directory / 'case.json')
        request_rows = rows(directory / 'requests.jsonl')
        good = [r for r in request_rows.values() if r.get('ok')]
        audits = []
        log = directory / 'server.log'
        if log.exists():
            for line in log.read_text(errors='replace').splitlines():
                if 'sampler_audit {' in line:
                    try:
                        audits.append(json.loads(line[line.index('{'):]))
                    except ValueError:
                        pass
        cases[directory.name] = {'case': case, 'summary': read(path),
            'requests': request_rows, 'source': str(path.relative_to(root)),
            'grammar_checked': sum('json_valid' in r for r in good),
            'grammar_valid': sum(r.get('json_valid') is True for r in good),
            'last_sampler_audit': audits[-1] if audits else None,
            'server_token_ms_median': median([r.get('timings', {}).get('predicted_per_token_ms') for r in good]),
            'model_logprob_values_retained': any(bool(r.get('completion_probabilities')) for r in good)}
    pairs = []
    for name, variant in cases.items():
        case = variant['case']
        if case.get('variant') != 'fused':
            continue
        baseline = next(((n, c) for n, c in cases.items()
            if c['case'].get('variant') == 'baseline'
            and c['case'].get('comparison_group') == case.get('comparison_group')
            and c['case'].get('repeat', 0) == case.get('repeat', 0)), None)
        if baseline is None:
            continue
        base_name, base = baseline
        matched = token_equal = text_equal = 0
        probability_requests = probability_equal = probability_entries = alternative_entries = 0
        mismatches = []
        for index in base['requests'].keys() & variant['requests'].keys():
            a, b = base['requests'][index], variant['requests'][index]
            if not a.get('ok') or not b.get('ok'):
                continue
            if not a.get('prompt_sha256') or a.get('prompt_sha256') != b.get('prompt_sha256'):
                continue
            if (a.get('temperature'), a.get('requested_output_tokens')) != (b.get('temperature'), b.get('requested_output_tokens')):
                continue
            matched += 1
            token_equal += a.get('tokens') == b.get('tokens')
            text_equal += a.get('output_sha256') == b.get('output_sha256')
            if a.get('tokens') != b.get('tokens'):
                mismatches.append(index)
            probabilities_a = a.get('completion_probabilities', [])
            probabilities_b = b.get('completion_probabilities', [])
            if probabilities_a and probabilities_b:
                probability_requests += 1
                probability_equal += probabilities_a == probabilities_b
                probability_entries += len(probabilities_a)
                alternative_entries += sum(len(entry.get('top_logprobs', [])) for entry in probabilities_a)

        changes = {}
        for metric in ('aggregate_output_tps', 'ttft_median_ms', 'request_median_s', 'decode_tps_median'):
            a, b = base['summary'].get(metric), variant['summary'].get(metric)
            if isinstance(a, (int, float)) and a > 0 and isinstance(b, (int, float)):
                changes[metric] = 100 * (b / a - 1)
        pairs.append({'baseline': base_name, 'variant': name, 'comparison_group': case.get('comparison_group'),
            'repeat': case.get('repeat', 0), 'change_percent': changes, 'matched_requests': matched,
            'equal_token_arrays': token_equal, 'equal_text_hashes': text_equal,
            'different_token_indices': mismatches,
            'probability_requests_compared': probability_requests,
            'equal_completion_probability_arrays': probability_equal,
            'returned_token_probability_entries_compared': probability_entries,
            'returned_top_alternative_entries_compared': alternative_entries})
    native_groups, native_correctness = {}, []
    for path in sorted(args.native.glob('native-sampler-*.json')):
        data = read(path)
        for row in data.get('rows', []):
            if row.get('kind') == 'native_sampler_correctness':
                native_correctness.append({'source': str(path), **row})
            if row.get('kind') != 'native_sampler_tape':
                continue
            key = (row['M'], row.get('masked'), row.get('temperature'))
            native_groups.setdefault(key, {}).setdefault(row['mode'], []).append(row['us_per_chain'])
    native = []
    for (m, masked, temperature), modes in sorted(native_groups.items()):
        medians = {mode: median(values) for mode, values in modes.items()}
        split = medians.get('split')
        native.append({'M': m, 'masked': masked, 'temperature': temperature,
            'median_us': medians, 'repeat_records': {k: len(v) for k, v in modes.items()},
            'latency_change_percent': {k: 100 * (v / split - 1) for k, v in medians.items()
                                       if split and k != 'reset_copy_only'}})
    matrix = HERE / 'sampler-promotion-matrix.json'
    pending = [c['id'] for c in read(matrix) if c['id'] not in cases] if matrix.exists() else []
    notes = [
        'Prepared top-k initially appeared faster at M8, but order-controlled repeats overturned the signal; it remains experimental and off by default.',
        'Production fuses temperature/mask only when masking and nonidentity early temperature are both needed and no direct-greedy rows exist. Identity early-temperature dispatches are omitted.',
        'Native timings are synthetic complete sampling chains including reset copies, not model throughput. M counts sampled logits positions, not simultaneous hosted sessions. HIP-event intervals can include CPU launch gaps.',
        'The native temperature/mask M1 result at temperature0.6 is a component latency reduction; it must not be presented as a model throughput gain.',
        'Model runs are small paired exploratory samples. ABBA ordering reduces order bias but does not establish a population confidence interval or production p95.',
        'Sampler audit counters include warmup requests. The last saved record proves issued operations, not an exact count restricted to measured requests.',
        'Nonempty completion_probabilities arrays are compared exactly on matched prompts, including returned token logprobs, top alternatives, IDs and bytes. This establishes returned API numeric parity for those checked requests, not internal GPU state identity; requests without retained probability arrays are not numerically compared.',
        'Missing or failed cases remain visible. Exact token differences require investigation; unchanged sampling order and native candidate equality are separate evidence.',
    ]
    serializable_cases = {name: {k: v for k, v in case.items() if k != 'requests'} for name, case in cases.items()}
    report = {'cases': serializable_cases, 'pairs': pairs, 'native_order_controlled': native,
              'native_correctness': native_correctness, 'pending_cases': pending, 'notes': notes}
    root.mkdir(parents=True, exist_ok=True)
    (root / 'measurements.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['# Sampler promotion validation', '',
        'The production candidate promotes temperature/mask fusion and removes identity temperature launches. Prepared top-k remains research only: its first apparent improvement did not survive order-controlled repeats.', '',
        '## Model observations', '', '| Case | OK requests | Output tok/s | Median TTFT ms | Median token ms | JSON valid/checked |',
        '|---|---:|---:|---:|---:|---:|']
    for name, item in cases.items():
        s = item['summary']
        lines.append(f"| [{name}]({item['source']}) | {s.get('successful_requests')}/{s.get('requests')} | {fmt(s.get('aggregate_output_tps'))} | {fmt(s.get('ttft_median_ms'))} | {fmt(item['server_token_ms_median'])} | {item['grammar_valid']}/{item['grammar_checked']} |")
    lines += ['', '## Paired model comparisons', '', '| Pair | Throughput change | TTFT change | Equal token arrays | Equal probability arrays |', '|---|---:|---:|---:|---:|']
    for pair in pairs:
        lines.append(f"| {pair['baseline']} → {pair['variant']} | {fmt(pair['change_percent'].get('aggregate_output_tps'))}% | {fmt(pair['change_percent'].get('ttft_median_ms'))}% | {pair['equal_token_arrays']}/{pair['matched_requests']} | {pair['equal_completion_probability_arrays']}/{pair['probability_requests_compared']} |")
    lines += ['', '## Native medians over controlled order', '', '| M | Masked | Temp | Split us | Temp/mask us | Prepared top-k us |', '|---:|---|---:|---:|---:|---:|']
    for item in native:
        m = item['median_us']
        lines.append(f"| {item['M']} | {item['masked']} | {fmt(item['temperature'])} | {fmt(m.get('split'))} | {fmt(m.get('temp_mask_fused'))} | {fmt(m.get('topk_prepared'))} |")
    lines += ['', '## Issued stages', '', '| Case | Temperature | Mask | Temp/mask | Ordinary top-k | Prepared top-k |', '|---|---:|---:|---:|---:|---:|']
    for name, item in cases.items():
        audit = item['last_sampler_audit']
        stages = audit.get('successful_issues', {}) if audit else {}
        lines.append(f"| {name} | {stages.get('temperature', '—')} | {stages.get('mask', '—')} | {stages.get('temp_mask', '—')} | {stages.get('topk', '—')} | {stages.get('topk_prepared', '—')} |")
    lines += ['', '## Limits', ''] + ['- ' + note for note in notes]
    if pending:
        lines += ['- Pending summaries: ' + ', '.join(pending) + '.']
    lines += ['', 'Full measurements and native correctness records: [measurements.json](measurements.json).', '']
    (root / 'README.md').write_text('\n'.join(lines))
    print(f'Wrote {len(cases)} model cases, {len(pairs)} pairs, {len(native)} native configurations to {root}')

if __name__ == '__main__':
    main()
