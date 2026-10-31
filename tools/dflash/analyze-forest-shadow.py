#!/usr/bin/env python3
"""Summarize unconstrained counterfactual yield; never a throughput result."""
import argparse
import json
import re
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('log', type=Path)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
pattern = r'FOREST_SHADOW pos=(\d+) e7=([\d.e+-]+) e6=([\d.e+-]+) gain=([\d.e+,\-]+)'
rows = []
for pos, e7, e6, gains in re.findall(pattern, a.log.read_text()):
    e7, e6 = float(e7), float(e6)
    gains = list(map(float, gains.split(',')))
    assert len(gains) == 5
    delta = [e6 + g - e7 for g in gains]
    rows.append(dict(position=int(pos), expected_seven=e7, expected_six=e6,
                     rescue_gain=gains, net_gain=delta))
assert rows, 'no shadow observations'
n = len(rows)
report = dict(
    interpretation='EOS and output caps omitted. Differences are unconstrained counterfactuals, not guaranteed bounds. Oracle uses current target information unavailable to history-only admission.',
    rounds=n,
    mean_seven=sum(r['expected_seven'] for r in rows)/n,
    mean_six=sum(r['expected_six'] for r in rows)/n,
    fixed_depth_mean_net=[sum(r['net_gain'][d] for r in rows)/n for d in range(5)],
    oracle_branch_or_chain_mean_gain=sum(max(0, *r['net_gain']) for r in rows)/n,
    positive_oracle_rounds=sum(max(r['net_gain']) > 1e-8 for r in rows),
    samples=rows)
a.out.write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='samples'}, indent=2))
