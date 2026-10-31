#!/usr/bin/env python3
"""Summarize bounded native completion traces, retaining exact kernel names."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def summarize(trace):
    if trace.get('valid') is not True:
        raise ValueError('native trace is incomplete or invalid; attribution refused')
    frequency = trace['gpu_ticks_per_second']
    if frequency <= 0 or not trace['dispatches']:
        raise ValueError('missing timestamp frequency or dispatches')
    kernels = defaultdict(lambda: {'dispatches': 0, 'replays': 0, 'gpu_ms': 0.0})
    phases = defaultdict(lambda: {'dispatches': 0, 'gpu_ms': 0.0})
    intervals = []
    for dispatch in trace['dispatches']:
        if not dispatch['complete'] or not dispatch['timestamp_valid']:
            raise ValueError('dispatch lacks a valid completed timestamp')
        start, end = dispatch['start_tick'], dispatch['end_tick']
        if end < start:
            raise ValueError('reversed dispatch timestamps')
        milliseconds = (end-start)*1000/frequency
        kernel = kernels[dispatch['kernel']]
        kernel['dispatches'] += 1
        kernel['replays'] += bool(dispatch['replay'])
        kernel['gpu_ms'] += milliseconds
        phase = phases[dispatch['phase']]
        phase['dispatches'] += 1
        phase['gpu_ms'] += milliseconds
        intervals.append((start, end))
    intervals.sort()
    covered, begin, end = 0, *intervals[0]
    for a, b in intervals[1:]:
        if a > end:
            covered += end-begin
            begin, end = a, b
        else:
            end = max(end, b)
    covered += end-begin
    span = max(b for _, b in intervals)-intervals[0][0]
    return {'valid': True, 'dispatches': len(intervals), 'phases': dict(phases),
            'kernels': [{'name': name, **row} for name, row in
                        sorted(kernels.items(), key=lambda pair: -pair[1]['gpu_ms'])],
            'recorded_gpu_span_ms': span*1000/frequency,
            'recorded_kernel_union_ms': covered*1000/frequency,
            'span_not_covered_by_recorded_kernels_ms': (span-covered)*1000/frequency,
            'scope': 'Diagnostic completion-signal overhead; bounded steps only. Summed times can overlap across queues. Uncovered span includes unrecorded copies or work and is not attributed to host submission. Not uninstrumented throughput.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(summarize(json.loads(args.trace.read_text())), indent=2)+'\n')
