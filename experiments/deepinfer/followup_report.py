#!/usr/bin/env python3
"""Regenerate the C1/11-GiB follow-up report from saved artifacts only."""
import argparse
import hashlib
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def describe(values):
    v = [x for x in values if isinstance(x, (int, float))]
    return {'n': len(v), 'mean': statistics.mean(v) if v else None,
            'median': statistics.median(v) if v else None,
            'min': min(v) if v else None, 'max': max(v) if v else None,
            'stdev': statistics.stdev(v) if len(v) > 1 else None}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def requests(path):
    rows, duplicates = {}, 0
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        duplicates += row.get('index') in rows
        rows[row.get('index')] = row
    return sorted(rows.values(), key=lambda r: r.get('index', -1)), duplicates


def request_metrics(rows):
    good = [r for r in rows if r.get('ok')]
    generation_seconds = sum(r.get('timings', {}).get('predicted_ms', 0) for r in good) / 1000
    generated_after_first = sum(max(0, r.get('timings', {}).get('predicted_n', 0) - 1) for r in good)
    draft = sum(r.get('timings', {}).get('draft_n', 0) for r in good)
    accepted = sum(r.get('timings', {}).get('draft_n_accepted', 0) for r in good)
    return {'requests': len(rows), 'successful_requests': len(good),
        'ttft_ms': describe([r.get('ttft_ms') for r in good]),
        'generation_ms': describe([r.get('timings', {}).get('predicted_ms') for r in good]),
        'elapsed_s': describe([r.get('elapsed_s') for r in good]),
        'cached_tokens': describe([r.get('timings', {}).get('cache_n') for r in good]),
        'recomputed_tokens': describe([r.get('timings', {}).get('prompt_n') for r in good]),
        'generation_only_tps': generated_after_first / generation_seconds if generation_seconds else None,
        'generation_seconds': generation_seconds, 'generated_after_first_tokens': generated_after_first,
        'draft_tokens': draft, 'accepted_draft_tokens': accepted,
        'draft_acceptance_fraction': accepted / draft if draft else None}


def native_profile(text):
    """Only the LAST cumulative table is counted, never periodic plus shutdown tables."""
    headers = list(re.finditer(r'per-op timing, rank (\d+)\.', text))
    result = {'tables_seen': len(headers), 'selection': 'last cumulative table only', 'operations': []}
    if headers:
        last = headers[-1]
        result['rank'] = int(last.group(1))
        block = text[last.end():]
        total = re.search(r'^\s*total\s+([0-9.]+)\s*$', block, re.M)
        if total:
            result['total_profiled_ms'] = float(total.group(1))
            block = block[:total.start()]
        pattern = re.compile(r'^\s*(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+(dev|host)\s+'
                             r'(-|[0-9.]+)\s+(\S+)\s+(.*?)\s+#(\d+)\s+(.*)$', re.M)
        for m in pattern.finditer(block):
            result['operations'].append({'calls': int(m[1]), 'total_ms': float(m[2]),
                'us_per_call': float(m[3]), 'site': m[4], 'op': m[6], 'geometry': m[7],
                'op_index': int(m[8]), 'weight': m[9]})
        result['sampler_operations'] = [o for o in result['operations']
                                        if o['op'].startswith(('sample_', 'sampler_'))]
        result['sampler_timing_rows_present'] = bool(result['sampler_operations'])
        by_op = defaultdict(lambda: {'calls': 0, 'total_ms': 0})
        for op in result['sampler_operations']:
            by_op[op['op']]['calls'] += op['calls']
            by_op[op['op']]['total_ms'] += op['total_ms']
        result['sampler_by_op'] = dict(by_op)
        sampler_ms = sum(o['total_ms'] for o in result['sampler_operations'])
        result['sampler_total_ms'] = sampler_ms
        result['sampler_share_of_profiled_time'] = sampler_ms / result['total_profiled_ms'] \
            if result.get('total_profiled_ms') else None
    audit = []
    for match in re.finditer(r'sampler_audit (\{[^\n]+\})', text):
        try:
            audit.append(json.loads(match[1]))
        except ValueError:
            pass
    result['last_sampler_audit'] = audit[-1] if audit else None
    result['audit_records_seen'] = len(audit)
    result['note'] = 'Profiling changes scheduling. Tables/audits include warmup unless otherwise instrumented; not serving speed measurements.'
    return result


def case_record(path):
    summary = read(path / 'summary.json', {})
    case = read(path / 'case.json', {})
    invocation = read(path / 'invocation.json', {})
    rows, duplicate = requests(path / 'requests.jsonl')
    log = (path / 'server.log').read_text(errors='replace') if (path / 'server.log').exists() else ''
    measured_log = log.rsplit('prefix cache: reset', 1)[-1] if 'prefix cache: reset' in log else ''
    snapshot = {'scope': 'after last prefix-cache reset marker; excludes warmup',
        'reset_marker_present': 'prefix cache: reset' in log,
        'captures': len(re.findall(r'draft-snapshot: captured ', measured_log)),
        'restores': len(re.findall(r'draft-snapshot: restored ', measured_log)),
        'capture_details': [dict(position=int(p), bytes=int(b), slot=int(s)) for p, b, s in
                            re.findall(r'draft-snapshot: captured position=(\d+) bytes=(\d+) slot=(\d+)', measured_log)],
        'restore_details': [dict(position=int(p), blocks=int(b), slot=int(s)) for p, b, s in
                            re.findall(r'draft-snapshot: restored position=(\d+) blocks=(\d+) slot=(\d+)', measured_log)]}
    snapshot['enabled'] = case.get('env', {}).get('RADIANCE_EXP_DFLASH_SNAPSHOT') == '1'
    warm = [r for r in rows if r.get('ok') and r.get('timings', {}).get('cache_n', 0) > 0]
    snapshot['warm_cache_hit_requests'] = len(warm)
    snapshot['potential_warm_restore_opportunities'] = len(warm) if snapshot['enabled'] else 0
    snapshot['restore_count_matches_all_warm_requests'] = snapshot['restores'] == len(warm) \
        if snapshot['enabled'] and warm else None
    snapshot['restores_per_warm_request'] = snapshot['restores'] / len(warm) if warm else None
    snapshot['eligibility_note'] = ('Warm target-cache hits are potential opportunities, not guaranteed '
        'compatible draft snapshot hits. Exact checkpoint/token/window identity can require legitimate fallback.')
    starts = list(re.finditer(r'^.*\breq (\S+) completion stream .*$', measured_log, re.M))
    snapshot['per_request_execution'] = []
    for index, begin in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(measured_log)
        segment = measured_log[begin.end():end]
        row = rows[index] if index < len(rows) else {}
        snapshot['per_request_execution'].append({'request_id': begin[1], 'index': row.get('index'),
            'cache_n': row.get('timings', {}).get('cache_n'),
            'captures': len(re.findall(r'draft-snapshot: captured ', segment)),
            'restores': len(re.findall(r'draft-snapshot: restored ', segment)),
            'restore_positions': [int(v) for v in re.findall(r'draft-snapshot: restored position=(\d+)', segment)]})
    snapshot['request_log_alignment_complete'] = len(starts) == len(rows)
    snapshot['distinct_capture_positions'] = sorted({d['position'] for d in snapshot['capture_details']})
    snapshot['distinct_restore_positions'] = sorted({d['position'] for d in snapshot['restore_details']})
    snapshot['multiple_restored_checkpoints_observed'] = len(snapshot['distinct_restore_positions']) > 1
    samples = read(path / 'samples.json', [])
    telemetry = defaultdict(list)
    for sample in samples:
        for board in sample.get('gpu_telemetry', []):
            for key, value in board.items():
                if key in ('gpu_busy_percent', 'mem_info_vram_used', 'temp1_input', 'temp2_input',
                           'power1_average', 'power1_input'):
                    try:
                        telemetry[key].append(float(value))
                    except (ValueError, TypeError):
                        pass
    evidence = []
    for row in rows:
        evidence.append({k: row.get(k) for k in ('index', 'ok', 'kind', 'ttft_ms', 'elapsed_s',
            'timings', 'prompt_sha256', 'output_sha256', 'temperature', 'requested_output_tokens',
            'stop_type', 'json_valid', 'schema_valid')})
        evidence[-1]['token_count'] = len(row.get('tokens', []))
        evidence[-1]['token_array_sha256'] = hashlib.sha256(json.dumps(row.get('tokens')).encode()).hexdigest()
    delta = summary.get('stats_delta', {})
    decode_steps, decode_ns = delta.get('steps_decode', 0), delta.get('step_ns_decode', 0)
    result = {'id': case.get('id', path.name), 'path': str(path), 'case': case, 'summary': summary,
        'successful_and_in_scope': bool(summary.get('ok') and case.get('max_seqs') == 1 and
            case.get('concurrency') == 1 and case.get('headroom_mib') == 11264),
        'invocation': invocation, 'duplicate_request_indices': duplicate,
        'all_requests': request_metrics(rows),
        'warm_requests': request_metrics([r for r in rows if r.get('timings', {}).get('cache_n', 0) > 0]),
        'cold_requests': request_metrics([r for r in rows if r.get('timings', {}).get('cache_n', 0) == 0]),
        'per_kind': {kind: request_metrics([r for r in rows if r.get('kind') == kind])
                     for kind in sorted({r.get('kind', 'unknown') for r in rows})},
        'snapshot': snapshot, 'requests': evidence,
        'decode_iteration_cost': {'decode_steps': decode_steps, 'charged_decode_ns': decode_ns,
            'mean_ms_per_decode_step': decode_ns / decode_steps / 1e6 if decode_steps else None,
            'output_tokens_per_decode_step': sum(max(0, r.get('timings', {}).get('predicted_n', 0) - 1)
                for r in rows if r.get('ok')) / decode_steps if decode_steps else None,
            'definition': 'Scheduler charged decode iteration including target, drafter and driver work; not pure target kernel time. Output count excludes first tokens produced by prefill.'},
        'board_telemetry': {k: describe(v) for k, v in telemetry.items()},
        'board_telemetry_samples': [{'at': s.get('at'), 'gpu_telemetry': s.get('gpu_telemetry', [])}
                                    for s in samples],
        'telemetry_units': {'temp1_input': 'millidegrees Celsius', 'temp2_input': 'millidegrees Celsius',
                           'power1_average': 'microwatts', 'power1_input': 'microwatts',
                           'mem_info_vram_used': 'bytes', 'gpu_busy_percent': 'percent'},
        'startup_capacity_evidence': [line for line in log.splitlines() if any(t in line for t in
            ('pool backs', '--gpu-headroom-mib ', 'kv_attn ', 'kv_draft ', 'unclaimed '))],
        'profile': native_profile(log),
        'input_sha256': {p.name: digest(p) for p in path.iterdir() if p.is_file() and p.name in
            ('case.json', 'summary.json', 'requests.jsonl', 'invocation.json', 'samples.json', 'server.log')}}
    return result, rows


def token_match(a, b):
    pairs = []
    by_index = {r.get('index'): r for r in b}
    for x in a:
        y = by_index.get(x.get('index'))
        if not y or not x.get('ok') or not y.get('ok') or not x.get('prompt_sha256'):
            continue
        if any(x.get(k) != y.get(k) for k in ('prompt_sha256', 'temperature', 'requested_output_tokens')):
            continue
        tx, ty = x.get('tokens'), y.get('tokens')
        mismatch = next((i for i, (u, v) in enumerate(zip(tx, ty)) if u != v), None) \
            if isinstance(tx, list) and isinstance(ty, list) else None
        if mismatch is None and isinstance(tx, list) and isinstance(ty, list) and len(tx) != len(ty):
            mismatch = min(len(tx), len(ty))
        pairs.append({'index': x.get('index'), 'prompt_sha256': x['prompt_sha256'],
            'equal_token_arrays': tx == ty if isinstance(tx, list) and isinstance(ty, list) else None,
            'first_different_token_index': mismatch,
            'token_counts': [len(tx) if isinstance(tx, list) else None, len(ty) if isinstance(ty, list) else None],
            'equal_output_sha256': x.get('output_sha256') == y.get('output_sha256'),
            'cached_tokens': [x.get('timings', {}).get('cache_n'), y.get('timings', {}).get('cache_n')]})
    return {'matched_requests': len(pairs), 'equal_token_arrays': sum(p['equal_token_arrays'] is True for p in pairs),
            'equal_output_hashes': sum(p['equal_output_sha256'] for p in pairs), 'pairs': pairs}


def ratio(candidate, baseline):
    return 100 * (candidate / baseline - 1) if isinstance(candidate, (int, float)) and baseline else None


def report(root, native_root, shape_root=None, chat_root=None, growing_root=None, moving_root=None,
           timeline_root=None):
    bases = [root, native_root] + [p for p in (shape_root, chat_root, growing_root, moving_root) if p is not None]
    cases, raw = {}, {}
    for base in bases:
        for path in sorted(base.glob('*/summary.json')):
            # Superseded artifacts are outside these two explicitly selected roots.
            item, rows = case_record(path.parent)
            cases[item['id']] = item
            raw[item['id']] = rows
    groups = defaultdict(lambda: defaultdict(list))
    for item in cases.values():
        config = item['case']
        if config.get('comparison_group') and item['successful_and_in_scope']:
            groups[config['comparison_group']][config.get('variant', 'unknown')].append(item)
    comparisons = {}
    for group, variants in groups.items():
        values = {}
        for variant, selected in variants.items():
            values[variant] = {'case_ids': [i['id'] for i in selected],
                'total_output_tps': describe([i['summary'].get('aggregate_output_tps') for i in selected]),
                'generation_only_tps': describe([i['all_requests']['generation_only_tps'] for i in selected]),
                'all_request_elapsed_s': describe([i['all_requests']['elapsed_s']['median'] for i in selected]),
                'all_request_ttft_ms': describe([i['all_requests']['ttft_ms']['median'] for i in selected]),
                'warm_ttft_ms': describe([i['warm_requests']['ttft_ms']['median'] for i in selected]),
                'warm_generation_ms': describe([i['warm_requests']['generation_ms']['median'] for i in selected]),
                'warm_elapsed_s': describe([i['warm_requests']['elapsed_s']['median'] for i in selected]),
                'warm_generation_only_tps': describe([i['warm_requests']['generation_only_tps'] for i in selected])}
        paired = []
        baseline = {i['case'].get('repeat'): i for i in variants.get('baseline', [])}
        for variant, selected in variants.items():
            if variant == 'baseline':
                continue
            for item in selected:
                reference = baseline.get(item['case'].get('repeat'))
                if reference:
                    paired.append({'baseline': reference['id'], 'candidate': item['id'],
                        'repeat': item['case'].get('repeat'),
                        'total_output_tps_change_percent': ratio(item['summary'].get('aggregate_output_tps'), reference['summary'].get('aggregate_output_tps')),
                        'generation_only_tps_change_percent': ratio(item['all_requests']['generation_only_tps'], reference['all_requests']['generation_only_tps']),
                        'warm_ttft_change_percent': ratio(item['warm_requests']['ttft_ms']['median'], reference['warm_requests']['ttft_ms']['median']),
                        'tokens': token_match(raw[reference['id']], raw[item['id']])})
        comparisons[group] = {'variants': values, 'paired_repeats': paired,
            'aggregation': 'Equal-weight independent-run statistics; warm cache_n>0 only. ABBA order comes from planned matrix, not filename order.'}
    native_files, component = [], defaultdict(list)
    native_pairs = []
    for path in sorted(native_root.glob('native-sampler-[0-9].json')):
        item = read(path, {})
        native_files.append({'path': str(path), 'sha256': digest(path), 'returncode': item.get('returncode'),
                             'argv': item.get('argv'), 'rows': item.get('rows', [])})
        if item.get('returncode') != 0:
            continue
        for row in item.get('rows', []):
            if row.get('kind') == 'native_sampler_tape':
                component[(row['M'], row['mode'])].append(row['us_per_chain'])
        for m in (1, 8):
            rows = {r.get('mode'): r for r in item.get('rows', []) if r.get('M') == m}
            if 'split' in rows and 'temp_mask_fused' in rows:
                a, b = rows['split'], rows['temp_mask_fused']
                native_pairs.append({'source': str(path), 'M': m, 'split_us': a['us_per_chain'],
                    'fused_us': b['us_per_chain'], 'latency_change_percent': ratio(b['us_per_chain'], a['us_per_chain']),
                    'candidate_and_token_parity': a.get('candidate_and_token_parity') and b.get('candidate_and_token_parity')})
    planned = []
    matrices = [('followup-matrix.json', root), ('native-profile-matrix.json', native_root)]
    if shape_root is not None:
        matrices.append(('shape-cost-matrix.json', shape_root))
    if chat_root is not None:
        matrices.append(('chat-matrix.json', chat_root))
    if growing_root is not None:
        matrices.append(('growing-prefix-matrix.json', growing_root))
    if moving_root is not None:
        matrices.append(('moving-checkpoint-matrix.json', moving_root))
    for filename, base in matrices:
        for case in read(HERE / filename, []):
            planned.append({'id': case['id'], 'comparison_group': case.get('comparison_group'),
                'variant': case.get('variant'), 'repeat': case.get('repeat'),
                'matrix': filename, 'order_in_matrix': len([p for p in planned if p['matrix'] == filename]),
                'status': 'completed' if cases.get(case['id'], {}).get('summary', {}).get('ok') else 'missing_or_unsuccessful',
                'expected_summary': str(base / case['id'] / 'summary.json')})
    timeline = []
    if timeline_root is not None:
        for path in sorted(timeline_root.glob('*/timeline-analysis.json')):
            failure = path.parent / 'failure.json'
            timeline.append({'path': str(path), 'analysis': read(path),
                'failure': read(failure), 'analysis_sha256': digest(path),
                'failure_sha256': digest(failure) if failure.exists() else None,
                'interpretation': 'Startup-failed traces with zero sampler markers cannot establish GPU idle gaps or pipeline opportunities.'})
    return {'scope': 'Single hosted sequence, TP1, 11 GiB reserve; M=8 native sampler means one speculative block, never eight hosted sessions.',
        'generation_only_definition': 'sum(predicted_n-1)/sum(predicted_ms/1000); server excludes first token from generation interval.',
        'cases': cases, 'comparisons': comparisons, 'planned_cases': planned,
        'timeline_attempts': timeline,
        'configuration_warnings': [name for name, item in cases.items() if
            item['case'].get('max_seqs') != 1 or item['case'].get('concurrency') != 1 or
            item['case'].get('headroom_mib') != 11264],
        'shape_cost_token_comparisons': [{'baseline': 'shape-true-no-drafter', 'candidate': name,
             'tokens': token_match(raw['shape-true-no-drafter'], raw[name])}
             for name in sorted(raw) if name.startswith('shape-verify-') and 'shape-true-no-drafter' in raw],
        'shape_cost_full7_token_comparisons': [{'baseline': 'shape-verify-7', 'candidate': name,
             'tokens': token_match(raw['shape-verify-7'], raw[name])}
             for name in sorted(raw) if name.startswith('shape-') and name != 'shape-verify-7'
             and 'shape-verify-7' in raw],
        'native_sampler': {'files': native_files, 'paired_repeats': native_pairs,
            'missing_expected_files': [str(native_root / f'native-sampler-{i}.json') for i in range(3)
                                       if not (native_root / f'native-sampler-{i}.json').exists()],
            'aggregate': [{'M': m, 'mode': mode, 'us_per_chain': describe(v)} for (m, mode), v in sorted(component.items())],
            'note': 'Synthetic complete native sampling chain with reset copy included; no serving/prefill/drafter cost. M denotes logits rows.'},
        'limitations': ['Two ABBA observations per variant are exploratory; no reliable confidence interval or p95 claim.',
            'Only successful C1/11-GiB cases enter aggregate serving comparisons; unsuccessful or out-of-scope artifacts remain in raw case evidence.',
            'Token/hash differences require investigation; neither success status nor stable acceptance proves distribution preservation.',
            'Per-op profiles/fences perturb timing and are separate from unprofiled serving comparisons.',
            'Snapshot log counts exclude warmup using the final cache-reset marker; startup capability notes alone do not prove restore execution.',
            'Growing-prefix input appends fixed user text per request, not generated assistant conversation history.',
            'No artifacts from superseded-diagnostics or superseded-sampler-profile are used.'],
        'host_metadata': {str(base / name): read(base / name) for base in bases
                          for name in ('host-before.json', 'host-after.json') if (base / name).exists()},
        'supplemental_validations': {str(base / 'output-validation.json'):
            {'sha256': digest(base / 'output-validation.json'), 'data': read(base / 'output-validation.json')}
            for base in bases if (base / 'output-validation.json').exists()}}


def fmt(value):
    return '—' if value is None else f'{value:.3f}'


def render(data):
    lines = ['# C1 follow-up experiments', '', data['scope'], '',
        'Generated solely from saved artifacts by `followup_report.py`. Raw paths, SHA256 digests, '
        'invocations, request timings, matched prompt/token evidence and memory observations are in '
        '[measurements.json](measurements.json). This report excludes the earlier superseded profiles.', '',
        '## Independent serving repeats', '',
        '| Group | Variant | Runs | Total output tok/s, mean | Generation-only tok/s, mean | All TTFT ms, mean | Warm TTFT ms, mean | Warm generation ms, mean | Warm request s, mean |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for group, entry in sorted(data['comparisons'].items()):
        for variant, v in sorted(entry['variants'].items()):
            lines.append(f"| {group} | {variant} | {len(v['case_ids'])} | {fmt(v['total_output_tps']['mean'])} | {fmt(v['generation_only_tps']['mean'])} | {fmt(v['all_request_ttft_ms']['mean'])} | {fmt(v['warm_ttft_ms']['mean'])} | {fmt(v['warm_generation_ms']['mean'])} | {fmt(v['warm_elapsed_s']['mean'])} |")
    lines += ['', 'Warm means `cache_n > 0`; cold requests are excluded from the warm columns. '
        'Generation-only throughput excludes prompt processing and the first generated token. '
        'Two ABBA observations per variant remain exploratory; individual requests are not independent repeat runs.', '',
        '## Paired token evidence', '']
    for group, entry in sorted(data['comparisons'].items()):
        for pair in entry['paired_repeats']:
            t = pair['tokens']
            lines.append(f"- {pair['baseline']} → {pair['candidate']}: {t['equal_token_arrays']}/{t['matched_requests']} exact token arrays; total throughput {fmt(pair['total_output_tps_change_percent'])}%, generation-only {fmt(pair['generation_only_tps_change_percent'])}%.")
    lines += ['', 'Matching requires request index, prompt SHA256, temperature and requested output length. '
        'Different outputs are evidence to inspect, not automatic proof of incorrect sampling.', '',
        '## Snapshot execution and memory', '']
    for name, item in sorted(data['cases'].items()):
        if item['case'].get('comparison_group', '').startswith('prefix'):
            s = item['snapshot']
            lines.append(f"- {name}: warm requests {item['warm_requests']['successful_requests']}; after-reset captures {s['captures']}, restores {s['restores']} / {s['potential_warm_restore_opportunities']} potential warm opportunities; restored checkpoints {s['distinct_restore_positions']}; peak sampled VRAM {fmt((item['summary'].get('sampled_peak_card_vram_bytes') or 0) / 2**30)} GiB; configured reserve {item['case'].get('headroom_mib')} MiB.")
    lines += ['', 'Startup capacity lines, binary hashes, sampler acceptance, cache/recompute token counts '
        'and board power/temperature/clock source samples remain inspectable in measurements and raw artifacts. '
        'Growing-prefix cases append fixed user text per request, not generated assistant history. '
        'Warm target-cache hits can legitimately fall back if the single retained draft snapshot does not '
        'match the checkpoint/window; per-request restore positions and exact token comparisons are saved. '
        'The separate moving-checkpoint matrix appends a locally tokenized 2,245-token code suffix per '
        'request; actual distinct restored checkpoint positions, rather than the matrix name, establish '
        'whether checkpoint movement was exercised.', '',
        '## Supplemental shape-cost and natural-EOS chat tests', '',
        '| Case | Total tok/s | Generation-only tok/s | TTFT median ms | Draft acceptance |',
        '|---|---:|---:|---:|---:|']
    for name, item in sorted(data['cases'].items()):
        if name.startswith('shape-') or name.startswith('chat-'):
            a = item['all_requests']
            lines.append(f"| {name} | {fmt(item['summary'].get('aggregate_output_tps'))} | {fmt(a['generation_only_tps'])} | {fmt(a['ttft_ms']['median'])} | {fmt(a['draft_acceptance_fraction'])} |")
    lines += ['', 'Shape cases are C1 only: fixed eight-row proposals with a verification-prefix sweep, '
        'plus a genuinely disabled drafter control. This is not an adaptive confidence controller. '
        'Natural-EOS chat uses actual rendered Qwen prompts; generated lengths can differ, so compare '
        'per-kind timings, finish status and paired tokens rather than interpreting aggregate throughput alone.', '',
        '| Shape case | Mean charged decode iteration ms | Output tokens/iteration | Per-kind generation-only tok/s |',
        '|---|---:|---:|---|']
    for name, item in sorted(data['cases'].items()):
        if name.startswith('shape-'):
            cost = item['decode_iteration_cost']
            kinds = ', '.join(f"{kind}: {fmt(v['generation_only_tps'])}" for kind, v in item['per_kind'].items())
            lines.append(f"| {name} | {fmt(cost['mean_ms_per_decode_step'])} | {fmt(cost['output_tokens_per_decode_step'])} | {kinds} |")
    lines += ['', 'Charged iteration time includes draft and driver work. It is not isolated target GEMM '
        'latency. Shape sweeps are single observations per depth; per-kind results are workload-dependent '
        'and do not establish an adaptive-controller gain.', '',
        '## Native sampler components', '',
        '| Logits rows M | Chain | Repeats | Mean µs/chain | Min–max µs/chain |',
        '|---:|---|---:|---:|---:|']
    for item in data['native_sampler']['aggregate']:
        v = item['us_per_chain']
        lines.append(f"| {item['M']} | {item['mode']} | {v['n']} | {fmt(v['mean'])} | {fmt(v['min'])}–{fmt(v['max'])} |")
    lines += ['', data['native_sampler']['note'], '', '## Corrected serving profiles', '']
    profiles = [(name, item['profile']) for name, item in sorted(data['cases'].items())
                if item['profile'].get('tables_seen') or item['profile'].get('last_sampler_audit')]
    if not profiles:
        lines.append('Corrected profiles are not present yet. Earlier superseded tables are deliberately excluded.')
    for name, p in profiles:
        share = p.get('sampler_share_of_profiled_time')
        lines.append(f"- {name}: last of {p['tables_seen']} cumulative tables; sampler {fmt(p.get('sampler_total_ms'))} ms of {fmt(p.get('total_profiled_ms'))} ms ({fmt(100 * share) if share is not None else '—'}%). Stage execution proof: `{json.dumps(p.get('last_sampler_audit'))}`.")
        for op, value in sorted(p.get('sampler_by_op', {}).items()):
            lines.append(f"  - `{op}`: {value['calls']} calls, {fmt(value['total_ms'])} ms; {fmt(value['total_ms'] * 1000 / value['calls']) if value['calls'] else '—'} µs/call.")
    lines += ['', 'Only the last cumulative per-op table is counted; periodic and shutdown tables are never summed. '
        'Profiling alters scheduling and is not an end-to-end speed comparison.', '', '## Planned gaps', '']
    if data.get('timeline_attempts'):
        lines += ['The native timeline attempt is retained separately from successful serving cases:']
        for t in data['timeline_attempts']:
            a = t['analysis'] or {}
            lines.append(f"- `{t['path']}`: valid trace={a.get('valid_native_dispatch_trace')}; sampler markers={a.get('sampler_markers')}; startup failure={bool(t.get('failure'))}. No idle-gap or pipeline-gain conclusion follows.")
        lines.append('')
    missing = [p for p in data['planned_cases'] if p['status'] != 'completed']
    lines += [f"- {p['id']}: missing or unsuccessful." for p in missing] if missing else ['All cases in the saved follow-up/native-profile matrices have successful summaries.']
    lines += ['', 'Additional unmeasured work: full device-resident block look-ahead, an unfenced CPU/GPU idle-gap '
        'trace, multi-entry production draft-snapshot cache behavior, and fully helper-offloaded VAE shared inference.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=HERE / 'results/followup')
    parser.add_argument('--native-results', type=Path, default=HERE / 'results/followup-native')
    parser.add_argument('--shape-results', type=Path, default=HERE / 'results/followup-shapes')
    parser.add_argument('--chat-results', type=Path, default=HERE / 'results/followup-chat')
    parser.add_argument('--growing-results', type=Path, default=HERE / 'results/followup-growing')
    parser.add_argument('--moving-results', type=Path, default=HERE / 'results/followup-moving')
    parser.add_argument('--timeline-results', type=Path, default=HERE / 'results/followup-timeline')
    args = parser.parse_args()
    data = report(args.results, args.native_results, args.shape_results, args.chat_results,
                  args.growing_results, args.moving_results, args.timeline_results)
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / 'measurements.json').write_text(json.dumps(data, indent=2) + '\n')
    (args.results / 'README.md').write_text(render(data))
    print(json.dumps({'cases': len(data['cases']), 'groups': len(data['comparisons']),
        'missing': sum(p['status'] != 'completed' for p in data['planned_cases'])}))


if __name__ == '__main__':
    main()
