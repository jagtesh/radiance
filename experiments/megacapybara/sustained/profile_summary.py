#!/usr/bin/env python3
"""Summarize the last cumulative operator profile per rank; not serving TPS."""
import argparse
import collections
import json
from pathlib import Path
import re

HEADER = re.compile(r'per-op timing, rank (\d+)\.')
ROW = re.compile(r'^\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(host|dev)\s+([-\d.]+)\s+([\d.]+)\s+(\S+)\s+(.*?)\s+#(\d+)\s+(.*)$')
TOTAL = re.compile(r'^\s+total\s+([\d.]+)\s+\(waited ([\d.]+) ms besides\)')


def category(row):
    op, weight = row['op'], row['weight']
    if op in ('forest_state_pack', 'forest_kv_pack', 'forest_rows_pack'):
        return 'selected path commit'
    if 'dflash' in weight or op.startswith('dflash_select'):
        return 'drafter'
    if any(word in op for word in ('sample', 'verify', 'argmax', 'topk', 'top_k')):
        return 'sampling and verification'
    if any(word in op for word in ('gdn', 'conv')):
        return 'convolution and recurrent state'
    if any(word in op for word in ('attn', 'rope')):
        return 'attention and positions'
    if any(word in op for word in ('gemm', 'gemv', 'matmul')):
        return 'target projections'
    return 'other'


def summarize(text):
    latest, current = {}, None
    for line in text.splitlines():
        header = HEADER.search(line)
        if header:
            current = {'rank': int(header[1]), 'rows': []}
            continue
        if current is None:
            continue
        match = ROW.match(line)
        if match:
            calls, total, average, site, join, wait, op, geometry, index, weight = match.groups()
            row = dict(calls=int(calls), total_ms=float(total), us_per_call=float(average), site=site,
                       join_us=None if join == '-' else float(join), wait_us_per_call=float(wait),
                       op=op, geometry=geometry, index=int(index), weight=weight)
            row['category'] = category(row)
            current['rows'].append(row)
        total = TOTAL.match(line)
        if total:
            current.update(total_ms=float(total[1]), waited_ms=float(total[2]))
            latest[current['rank']] = current
            current = None
    if not latest or any(not rank['rows'] for rank in latest.values()):
        raise ValueError('No complete nonempty operator profile found')
    for rank in latest.values():
        grouped = collections.defaultdict(float)
        for row in rank['rows']:
            grouped[row['category']] += row['total_ms']
        rank['categories_ms'] = dict(sorted(grouped.items(), key=lambda item: -item[1]))
    return {'scope': 'Last complete cumulative instrumented profile per rank; includes prefill and warmup. Not uninstrumented round time or TPS.',
            'category_rule': 'Heuristic by op and first weight name; all original rows retained. Commit and host submission costs are not separately measured here.',
            'ranks': list(latest.values())}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('log', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    result = summarize(args.log.read_text())
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps([{k: v for k, v in rank.items() if k != 'rows'} for rank in result['ranks']], indent=2))
