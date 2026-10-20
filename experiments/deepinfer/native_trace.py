#!/usr/bin/env python3
"""Validate native AQL rocprofv3 CSV coverage and summarize observed dispatch gaps.

Does not call a GPU, alter services, or infer CPU stalls from missing GPU events.
"""
import argparse
import collections
import csv
import json
from pathlib import Path
import re
import statistics


def normalized(row):
    return {re.sub(r'[^a-z0-9]', '', key.lower()): val for key, val in row.items() if key}


def merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if not result or start > result[-1][1]:
            result.append([start, end])
        else:
            result[-1][1] = max(result[-1][1], end)
    return result


def analyze(directory, log):
    kernels, copies, files = [], [], []
    for path in sorted(directory.rglob('*.csv')):
        with path.open(newline='') as source:
            for raw in csv.DictReader(source):
                row = normalized(raw)
                if 'starttimestamp' not in row or 'endtimestamp' not in row:
                    continue
                kind = row.get('kind', '').upper()
                kernel = row.get('kernelname')
                iscopy = 'MEMORY_COPY' in kind or 'memory_copy' in path.name
                if not kernel and not iscopy:
                    continue
                start, end = int(row['starttimestamp']), int(row['endtimestamp'])
                if start < 0 or end < start:
                    raise ValueError('Invalid timestamp interval: ' + str(path))
                target = kernels if kernel else copies
                target.append({'start': start, 'end': end, 'name': kernel,
                               'queue': row.get('queueid', ''), 'agent': row.get('agentid', '')})
                if str(path) not in files:
                    files.append(str(path))
    if not kernels:
        return {'valid_native_dispatch_trace': False, 'error': 'No kernel dispatch rows: HSA/HIP API tracing alone cannot measure AQL GPU execution.', 'files': files}
    names = collections.Counter(row['name'] for row in kernels)
    def matching(name, token):
        return re.search(r'(?<![a-zA-Z0-9_])' + re.escape(token) + r'(?:<|\()', name) is not None
    tokens = {'topk': 'topk_kernel', 'pick': 'pick_kernel', 'argmax': 'argmax_kernel',
              'temperature': 'temp_kernel', 'temp_mask': 'temp_mask_kernel'}
    observed = {stage: sum(count for name, count in names.items() if matching(name, token))
                for stage, token in tokens.items()}
    audits = []
    text = log.read_text() if log else ''
    for line in text.splitlines():
        if 'sampler_audit ' in line:
            audits.append(json.loads(line.split('sampler_audit ', 1)[1]))
    expected = audits[-1].get('successful_issues', {}) if audits else {}
    comparisons = {stage: {'issues': expected[stage], 'dispatches': observed[stage],
                          'equal': expected[stage] == observed[stage]}
                   for stage in tokens if stage in expected}
    valid = bool('AQL backend' in text and comparisons and all(row['equal'] for row in comparisons.values())
                 and any(observed[s] > 0 for s in ('topk', 'argmax')))
    # Frame the visible interval with completed target sampling kernels to remove
    # most startup/model-loading time. Still includes request boundaries/warmup.
    markers = sorted(row['end'] for row in kernels
                     if matching(row['name'], 'pick_kernel') or matching(row['name'], 'argmax_kernel'))
    start, end = (markers[0], markers[-1]) if len(markers) > 1 else (
        min(row['start'] for row in kernels), max(row['end'] for row in kernels))
    intervals = merge((max(start, row['start']), min(end, row['end'])) for row in kernels + copies
                      if row['end'] > start and row['start'] < end)
    gaps = []
    previous = start
    for begin, finish in intervals:
        if begin > previous:
            gaps.append({'start_ns': previous, 'end_ns': begin, 'duration_ns': begin - previous})
        previous = max(previous, finish)
    if end > previous:
        gaps.append({'start_ns': previous, 'end_ns': end, 'duration_ns': end - previous})
    span = end - start
    occupied = sum(b - a for a, b in intervals)
    return {'valid_native_dispatch_trace': valid, 'files': files, 'kernel_dispatch_count': len(kernels),
        'memory_copy_count': len(copies), 'queues': sorted({row['queue'] for row in kernels}),
        'sampler_dispatch_counts': observed, 'sampler_audit_comparisons': comparisons,
        'sampler_markers': len(markers), 'window_start_ns': start, 'window_end_ns': end,
        'window_ns': span, 'observed_kernel_or_copy_union_ns': occupied,
        'no_observed_kernel_or_copy_ns': span - occupied,
        'no_observed_kernel_or_copy_fraction': (span - occupied) / span if span else None,
        'gap_count': len(gaps), 'gap_median_ns': statistics.median(g['duration_ns'] for g in gaps) if gaps else 0,
        'longest_100_gaps': sorted(gaps, key=lambda row: row['duration_ns'], reverse=True)[:100],
        'kernel_counts': dict(names.most_common()),
        'interpretation': 'Diagnostic trace only. Unobserved dispatch intervals are NOT proven CPU stalls or physical GPU idle; barriers, residency, page faults, omitted activity and request boundaries can contribute. Window spans first-to-last sampler completion and includes warmup/request gaps. API trace is not a CPU scheduler trace. Tool overhead changes execution; no unprofiled-throughput claim.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--server-log', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    result = analyze(args.directory, args.server_log)
    text = json.dumps(result, indent=2) + '\n'
    if args.out:
        args.out.write_text(text)
    else:
        print(text, end='')
    if not result['valid_native_dispatch_trace']:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
