#!/usr/bin/env python3
"""Aggregate saved runs without executing services or benchmarks."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

METRICS = ('aggregate_output_tps', 'ttft_median_ms', 'ttft_p95_ms',
           'request_median_s', 'request_p95_s', 'decode_tps_median', 'cached_tokens')
NOTES = [
    'Exploratory single-order runs do not estimate between-run variance; differences near 5% require independent repeats.',
    'Nearest-rank p95 with nine requests is the maximum; concurrency groups with different request counts are different load experiments.',
    'Output hash differences flag changed text, not automatic correctness failures: batch shapes and floating-point reductions can change generation even at temperature zero.',
    'Client ITL unrolls token_count at each SSE event timestamp, including within-speculative-burst zero gaps; this is observed delivery latency, not per-kernel or true GPU token timing.',
    'Shared baseline records ComfyUI service presence and VRAM reservation; absent a concurrent diffusion workload it does not measure ComfyUI slowdown.',
    'Profile fences and component microbenchmarks perturb or exclude serving work; HIP-event intervals can include CPU launch starvation gaps. Component latency is not an end-to-end server speedup.',
    'Repeated-prefix cases include the first cold request. Per-request cache_n separates cold and warm observations.',
]


def read(path):
    return json.loads(path.read_text())


def requests(path):
    rows = {}
    duplicates = 0
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        index = row.get('index')
        duplicates += index in rows
        rows[index] = row
    return rows, duplicates


def hashes(a, b):
    matched = token_equal = text_equal = 0
    mismatches = []
    for index in a.keys() & b.keys():
        x, y = a[index], b[index]
        if not (x.get('ok') and y.get('ok')):
            continue
        if not x.get('prompt_sha256') or x.get('prompt_sha256') != y.get('prompt_sha256'):
            continue
        if (x.get('temperature'), x.get('requested_output_tokens')) != (y.get('temperature'), y.get('requested_output_tokens')):
            continue
        matched += 1
        tx, ty = x.get('tokens'), y.get('tokens')
        same_tokens = tx == ty if tx is not None and ty is not None else None
        if same_tokens:
            token_equal += 1
        if x.get('output_sha256') == y.get('output_sha256'):
            text_equal += 1
        if same_tokens is False:
            mismatches.append(index)
    return {'matched_prompt_requests': matched, 'equal_token_arrays': token_equal,
            'equal_text_hashes': text_equal, 'different_token_request_indices': sorted(mismatches),
            'note': 'Match requires request index, exact prompt SHA256, temperature and requested generation length.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).parent / 'results')
    args = parser.parse_args()
    root = args.results.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cases, rows, warnings = {}, {}, []
    shared_gpu = {'profile': {}, 'cases': {}, 'comparisons': [],
        'limitation': 'Saved graph uses remote text encoding and local VAE. Full helper-offloaded VAE mode was not measured. Execution includes loading, remote encoder, sampling, VAE and saving; end-to-end includes polling.'}
    profile = root / 'shared-active/profile.json'
    if profile.exists():
        shared_gpu['profile'] = read(profile)
    for path in sorted(root.rglob('summary.json')):
        key = path.parent.relative_to(root).as_posix()
        summary = read(path)
        if key.startswith('superseded-'):
            warnings.append(f'{key}: retained superseded diagnostic; excluded from serving comparisons.')
            continue
        if key.startswith('shared-active/'):
            repeats = [read(p) for p in sorted(path.parent.glob('comfy-[0-9][0-9].json'))]
            item = {'summary': summary, 'source': str(path.relative_to(root)), 'repeat_records': repeats}
            for label, selected in [('cold_first', [r for r in repeats if r.get('index') == 0]),
                                    ('warm', [r for r in repeats if isinstance(r.get('index'), int) and r['index'] > 0]),
                                    ('all', repeats)]:
                good = [r for r in selected if r.get('ok')]
                part = {'requested_records': len(selected), 'successful_records': len(good)}
                for metric in ('execution_s', 'end_to_end_s', 'queue_s'):
                    values = [r[metric] for r in good if isinstance(r.get(metric), (int, float))]
                    part[metric + '_mean'] = statistics.mean(values) if values else None
                    part[metric + '_median'] = statistics.median(values) if values else None
                item[label] = part
            llm = path.parent / 'llm-summary.json'
            if llm.exists():
                item['llm_summary'] = read(llm)
                llm_rows, duplicate_llm = requests(path.parent / 'llm-requests.jsonl')
                item['llm_request_records'] = len(llm_rows)
                if duplicate_llm:
                    warnings.append(f'{key}: duplicate shared LLM request indices in raw log')
            shared_gpu['cases'][key] = item
            continue
        request_rows, duplicates = requests(path.parent / 'requests.jsonl')
        rows[key] = request_rows
        item = {'summary': summary, 'source': str(path.relative_to(root)),
                'case': read(path.parent / 'case.json') if (path.parent / 'case.json').exists() else {},
                'deduplicated_request_records': len(request_rows)}
        good = [r for r in request_rows.values() if r.get('ok')]
        item['per_kind'] = {}
        for kind in sorted({r.get('kind', 'unknown') for r in good}):
            selected = [r for r in good if r.get('kind', 'unknown') == kind]
            ttft = sorted(r['ttft_ms'] for r in selected if r.get('ttft_ms') is not None)
            elapsed = sorted(r['elapsed_s'] for r in selected if isinstance(r.get('elapsed_s'), (int, float)))
            count = sum(r.get('timings', {}).get('predicted_n', len(r.get('tokens', []))) for r in selected)
            wall = summary.get('wall_s')
            item['per_kind'][kind] = {'successful_requests': len(selected), 'output_tokens': count,
                'ttft_median_ms': statistics.median(ttft) if ttft else None,
                'request_p95_s': elapsed[max(0, math.ceil(len(elapsed) * .95) - 1)] if elapsed else None,
                'throughput_contribution_tps': count / wall if isinstance(wall, (int, float)) and wall > 0 else None,
                'throughput_definition': 'Kind output tokens divided by complete case wall time; contributions sum to aggregate throughput.'}
        server_itl = [r['timings']['predicted_per_token_ms'] for r in good
                      if isinstance(r.get('timings', {}).get('predicted_per_token_ms'), (int, float))]
        client_gaps = []
        for row in good:
            delivered = [event['at_ms'] for event in row.get('events', [])
                         for _ in range(max(0, int(event.get('token_count', 0))))]
            client_gaps.extend(b - a for a, b in zip(delivered, delivered[1:]))
        ordered = sorted(client_gaps)
        item['delivery_latency'] = {
            'server_predicted_per_token_ms_median': statistics.median(server_itl) if server_itl else None,
            'client_observed_itl_p95_ms': ordered[max(0, math.ceil(len(ordered) * .95) - 1)] if ordered else None,
            'client_token_gaps': len(ordered),
            'within_event_zero_gaps': sum(gap == 0 for gap in ordered),
            'definition': 'Unroll token_count at each SSE event timestamp, then pool consecutive within-request token gaps; same-burst zeros included. Not GPU token timing.'}
        item['grammar_validation'] = {'validated_requests': sum('json_valid' in r for r in good),
                                      'json_valid': sum(r.get('json_valid') is True for r in good),
                                      'json_invalid': sum(r.get('json_valid') is False for r in good)}
        peak = summary.get('sampled_peak_card_vram_bytes')
        samples_path = path.parent / 'samples.json'
        if peak is None and samples_path.exists():
            peak = max((card['vram_used'] for sample in read(samples_path)
                        for card in (sample.get('cards') or []) if 'vram_used' in card), default=None)
        item['sampled_peak_card_vram_bytes'] = peak
        item['token_array_hashes'] = {str(r['index']): hashlib.sha256(
            json.dumps(r['tokens'], separators=(',', ':')).encode()).hexdigest()
            for r in good if 'tokens' in r}
        for label, selected in [('cold', [r for r in good if r.get('timings', {}).get('cache_n', 0) == 0]),
                                ('cached', [r for r in good if r.get('timings', {}).get('cache_n', 0) > 0])]:
            ttft = [r['ttft_ms'] for r in selected if r.get('ttft_ms') is not None]
            item[label] = {'requests': len(selected), 'ttft_median_ms': statistics.median(ttft) if ttft else None}
        if duplicates:
            warnings.append(f'{key}: {duplicates} duplicate request indices; hash analysis uses last record, saved summary retains original run.')
        cases[key] = item
    for base_name, variant_name in [('comfy-only', 'radiance-resident'), ('comfy-only', 'radiance-active'),
                                    ('radiance-resident', 'radiance-active')]:
        base, variant = 'shared-active/' + base_name, 'shared-active/' + variant_name
        if base in shared_gpu['cases'] and variant in shared_gpu['cases']:
            changes = {}
            for phase in ('cold_first', 'warm', 'all'):
                a, b = shared_gpu['cases'][base][phase], shared_gpu['cases'][variant][phase]
                changes[phase] = {metric: 100 * (b[metric] / a[metric] - 1)
                    for metric in ('execution_s_mean', 'execution_s_median', 'end_to_end_s_median')
                    if isinstance(a.get(metric), (int, float)) and a[metric] > 0
                    and isinstance(b.get(metric), (int, float))}
            shared_gpu['comparisons'].append({'baseline': base, 'variant': variant, 'change_percent': changes})
    reference_path = root / 'shared-active/llm-only-reference/llm-summary.json'
    if reference_path.exists():
        reference = read(reference_path)
        shared_gpu['llm_only_reference'] = reference
        active = shared_gpu['cases'].get('shared-active/radiance-active', {}).get('llm_summary', {})
        shared_gpu['llm_active_vs_idle_change_percent'] = {
            metric: 100 * (active[metric] / reference[metric] - 1)
            for metric in ('aggregate_output_tps', 'ttft_median_ms', 'request_median_s')
            if isinstance(reference.get(metric), (int, float)) and reference[metric] > 0
            and isinstance(active.get(metric), (int, float))}
        reference_rows, _ = requests(reference_path.parent / 'llm-requests.jsonl')
        active_rows, _ = requests(root / 'shared-active/radiance-active/llm-requests.jsonl')
        shared_gpu['llm_matched_output_comparison'] = hashes(reference_rows, active_rows)
        shared_gpu['llm_reference_limitation'] = 'Same prose prompt builder and sequential load helper; idle reference runs after coexistence and service restoration. Durations and request counts differ; not randomized.'
    comparisons = []

    def pair(base, variant, opportunity):
        if base not in cases or variant not in cases:
            return
        x, y = cases[base]['summary'], cases[variant]['summary']
        deltas = {m: 100 * (y[m] / x[m] - 1) for m in METRICS
                  if isinstance(x.get(m), (int, float)) and x[m] != 0 and isinstance(y.get(m), (int, float))}
        comparisons.append({'opportunity': opportunity, 'baseline': base, 'variant': variant,
                            'both_successful': bool(x.get('ok') and y.get('ok')),
                            'change_percent': deltas, 'output_comparison': hashes(rows[base], rows[variant])})

    for key in cases:
        if key.startswith('config/') and key != 'config/dedicated-baseline':
            pair('config/dedicated-baseline', key, 'configuration')
    pair('shared-original-baseline', 'config/reserve11g', 'configuration-shared-reference')
    for base, variant, opp in [
        ('long-baseline', 'long-context-trim', '2-context-trim'),
        ('long32k-baseline', 'long32k-context-trim', '2-context-trim'),
        ('mixed-prefill-baseline', 'mixed-context-trim', '2-context-trim'),
        ('long-stage-profile', 'long-trim-stage-profile', '1-2-profile-diagnostics'),
        ('prefix-cold-baseline', 'prefix-cold-no-refill', '3-prefix-ablation'),
        ('prefix-reuse-baseline', 'prefix-reuse-no-refill', '3-prefix-ablation'),
        ('sample-baseline', 'sample-identity', '5-sampling'),
        ('grammar-baseline', 'grammar-fused', '5-sampling')]:
        pair('experiments/' + base, 'experiments/' + variant, opp)
    for c in (1, 4, 8, 16):
        for d in (0, 1, 3):
            pair(f'experiments/verify-c{c}-d7', f'experiments/verify-c{c}-d{d}', '4-verification-prefix')
    for key in cases:
        if key.startswith('calibrated/'):
            case = cases[key]['case']
            base = case.get('comparison_baseline', 'experiments/mixed-prefill-baseline')
            if case.get('env', {}).get('RADIANCE_EXP_PREFILL_BUDGET_MS'):
                pair(base, key, '6-prefill-time-budget')
    status = {
        '1-pipeline': 'Diagnostic DFlash stage measurements only. Block-drafter pipelining is not implemented; no pipeline speedup is claimed.',
        '2-context-trim': 'Opt-in conservative whole-context-pass trimming implemented. Full mixed-entry row compaction is not implemented.',
        '3-prefix-state': 'Safe target-prefix no-refill ablation implemented. Exact draft KV snapshot persistence is not implemented.',
        '4-verification-prefix': 'Fixed verification-prefix truncation implemented with unchanged proposal shape. Learned confidence and online verification controller are not implemented.',
        '5-sampling': 'Identity-temperature skip and temperature/mask fusion experiments implemented; not a general TileLang sampler port.',
        '6-prefill-budget': 'Calibrated per-chunk cost cap implemented. Not a whole-step deadline or cross-process GPU isolation.',
        'mxfp4-mlp': 'Existing gated-quant component measured where recorded. MXFP4 gate-up/SwiGLU/quant fusion is not implemented.',
        'lowbit-kv': 'Synthetic groupwise INT4 packing/reconstruction component only. Not DeepInfer FP4 KV and not integrated Qwen attention.',
    }
    extras = []
    for path in sorted(root.rglob('*.json')):
        if path.relative_to(root).parts[0].startswith('superseded-'):
            continue
        if path.name in ('measurements.json', 'summary.json', 'case.json', 'invocation.json'):
            continue
        if any(word in path.name.lower() for word in ('component', 'stage', 'profile', 'failure')):
            try:
                extras.append({'source': path.relative_to(root).as_posix(), 'data': read(path)})
            except ValueError:
                warnings.append(f'{path.relative_to(root)}: unreadable JSON')
    component_groups = {}
    for record in extras:
        data = record['data']
        if not isinstance(data, dict) or 'rows' not in data or data.get('returncode') != 0:
            continue
        for row in data['rows']:
            if row.get('kind') == 'metadata':
                continue
            key = row.get('kind', 'unknown') + ':M=' + str(row.get('M', 'n/a'))
            component_groups.setdefault(key, []).append(row)
    components = {}
    for key, selected in component_groups.items():
        names = set.intersection(*(set(row) for row in selected))
        medians = {name: statistics.median([row[name] for row in selected]) for name in names
                   if all(isinstance(row[name], (int, float)) and not isinstance(row[name], bool) for row in selected)}
        components[key] = {'repeat_records': len(selected), 'medians': medians,
                           'all_byte_mismatches_zero': all(row['byte_mismatches'] == 0 for row in selected)
                               if all('byte_mismatches' in row for row in selected) else None,
                           'scope': 'component latency only; HIP events may include host launch gaps; no serving gain established'}
    pending = []
    for group, matrix_name in [('config', 'config-matrix.json'), ('experiments', 'experiment-matrix.json'), ('calibrated', 'calibrated-matrix.json')]:
        matrix = Path(__file__).parent / matrix_name
        if matrix.exists():
            pending.extend(group + '/' + case['id'] for case in read(matrix)
                           if group + '/' + case['id'] not in cases)
    report = {'shared_gpu': shared_gpu, 'planned_cases_without_summary': pending, 'cases': cases, 'comparisons': comparisons, 'opportunity_status': status,
              'component_medians': components, 'component_and_diagnostic_records': extras, 'caveats': NOTES, 'warnings': warnings}
    (root / 'measurements.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['# Radiance + DeepInfer experiment measurements', '',
             'Generated from saved benchmark files. Positive throughput change means faster; negative latency change means faster. These exploratory measurements do not establish production adoption.', '',
             '## Observed serving runs', '',
             '| Run | Requests OK | Output tok/s | Median TTFT ms | p95 request s | Server token ms | Client ITL p95 ms | Sampled peak GiB | JSON valid/checked |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(x):
        return f'{x:.2f}' if isinstance(x, (int, float)) else '—'
    for key, item in cases.items():
        s = item['summary']
        lines.append(f"| [{key}]({item['source']}) | {s.get('successful_requests', 0)}/{s.get('requests', 0)} | {fmt(s.get('aggregate_output_tps'))} | {fmt(s.get('ttft_median_ms'))} | {fmt(s.get('request_p95_s'))} | {fmt(item['delivery_latency']['server_predicted_per_token_ms_median'])} | {fmt(item['delivery_latency']['client_observed_itl_p95_ms'])} | {fmt(item['sampled_peak_card_vram_bytes'] / 2**30 if item['sampled_peak_card_vram_bytes'] is not None else None)} | {item['grammar_validation']['json_valid']}/{item['grammar_validation']['validated_requests']} |")
    if shared_gpu['cases']:
        lines += ['', '## Shared GPU diffusion', '', shared_gpu['limitation'], '',
                  '| Mode | Phase | Successful repeats | Mean execution s | Median execution s | Median end-to-end s | LLM tok/s | LLM median TTFT ms |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for key, item in shared_gpu['cases'].items():
            llm = item.get('llm_summary', {})
            for phase in ('cold_first', 'warm'):
                part = item[phase]
                lines.append(f"| [{key}]({item['source']}) | {phase} | {part['successful_records']}/{part['requested_records']} | {fmt(part['execution_s_mean'])} | {fmt(part['execution_s_median'])} | {fmt(part['end_to_end_s_median'])} | {fmt(llm.get('aggregate_output_tps'))} | {fmt(llm.get('ttft_median_ms'))} |")
        lines += ['', 'Cold means first repeat (index 0); warm means indices 1 onward. LLM measurements span the entire concurrent phase, not each diffusion repeat; a final LLM request can finish after diffusion.', '']
        for comparison in shared_gpu['comparisons']:
            delta = comparison['change_percent']['warm'].get('execution_s_median')
            if delta is not None:
                lines.append(f"- Warm median execution: {comparison['baseline']} → {comparison['variant']}: {delta:+.2f}% (positive means slower diffusion).")
    if 'llm_only_reference' in shared_gpu:
        ref = shared_gpu['llm_only_reference']
        active = shared_gpu['cases'].get('shared-active/radiance-active', {}).get('llm_summary', {})
        lines += ['', f"Matched prose-only LLM load: idle {fmt(ref.get('aggregate_output_tps'))} tok/s, concurrent {fmt(active.get('aggregate_output_tps'))} tok/s; median TTFT {fmt(ref.get('ttft_median_ms'))} → {fmt(active.get('ttft_median_ms'))} ms.",
                  shared_gpu['llm_reference_limitation'], '']
    mixed = [(key, item) for key, item in cases.items() if 'mixed' in key or key.startswith('calibrated/')]
    if mixed:
        lines += ['', '## Mixed workload by request kind', '',
                  'Throughput columns are contributions to complete-case output tokens/second, not isolated kind capacity.', '',
                  '| Run / kind | Requests | Output tokens | Median TTFT ms | p95 request s | Throughput contribution tok/s |',
                  '|---|---:|---:|---:|---:|---:|']
        for key, item in mixed:
            for kind, part in item['per_kind'].items():
                lines.append(f"| {key} / {kind} | {part['successful_requests']} | {part['output_tokens']} | {fmt(part['ttft_median_ms'])} | {fmt(part['request_p95_s'])} | {fmt(part['throughput_contribution_tps'])} |")
    lines += ['', '## Paired comparisons', '', '| Baseline → variant | Throughput change | TTFT change | Equal token arrays |', '|---|---:|---:|---:|']
    for p in comparisons:
        h = p['output_comparison']
        lines.append(f"| {p['baseline']} → {p['variant']} | {fmt(p['change_percent'].get('aggregate_output_tps'))}% | {fmt(p['change_percent'].get('ttft_median_ms'))}% | {h['equal_token_arrays']}/{h['matched_prompt_requests']} |")
    lines += ['', '## Component medians', '',
              'These are component latencies, with possible CPU launch gaps inside HIP-event intervals. They do not establish server speedups. INT4 packing is synthetic, not FP4 Qwen attention.', '',
              '| Component | Repeats | Median values | Byte correctness |', '|---|---:|---|---|']
    for key, component in components.items():
        values = ', '.join(f'{name}={fmt(value)}' for name, value in sorted(component['medians'].items()) if name != 'M')
        correctness = component['all_byte_mismatches_zero']
        lines.append(f"| {key} | {component['repeat_records']} | {values} | {'all zero mismatches' if correctness is True else 'not tested' if correctness is None else 'mismatches present'} |")
    lines += ['', '## Opportunity coverage', '']
    for key, description in status.items():
        observed = [p for p in comparisons if p['opportunity'].startswith(key.split('-')[0] + '-')]
        lines.append(f'- **{key}:** {description} {len(observed)} saved paired comparisons.' if key[0].isdigit() else f'- **{key}:** {description}')
    lines += ['', 'Component and diagnostic records: ' + ', '.join(f"[{x['source']}]({x['source']})" for x in extras) + '.', '', '## Limits', '']
    if pending:
        lines += [f'- {len(pending)} matrix cases have no saved summary: ' + ', '.join(pending) + '.']
    lines += ['- ' + x for x in NOTES + warnings]
    lines += ['', 'Full values, token-array hashes, request-level equality checks and component records: [measurements.json](measurements.json).', '']
    (root / 'README.md').write_text('\n'.join(lines))
    print(f'Aggregated {len(cases)} runs, {len(comparisons)} comparisons into {root}')


if __name__ == '__main__':
    main()
