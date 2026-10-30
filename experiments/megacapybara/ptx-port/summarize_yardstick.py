#!/usr/bin/env python3
"""Aggregate two independently run, counterbalanced selector comparisons."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('receipts',type=Path,nargs='+')
ap.add_argument('--out',required=True,type=Path)
a=ap.parse_args()
if a.out.exists():raise FileExistsError(a.out)
groups={}
inputs=[]
plugin_hashes=set()
for path in a.receipts:
    raw=path.read_bytes()
    data=json.loads(raw)
    if not data['passed']:raise ValueError(f'failed receipt {path}')
    assert data['plugin_sha256_before']==data['plugin_sha256_after']
    plugin_hashes.add(data['plugin_sha256_before'])
    inputs.append({'path':str(path),'sha256':hashlib.sha256(raw).hexdigest()})
    for case in data['cases']:
        key=(case['sequences'],case['sampled'])
        group=groups.setdefault(key,{})
        for row in case['measurements']:group.setdefault(row['route'],[]).append(row['median_us'])
assert len(plugin_hashes)==1
rows=[]
for (sequences,sampled),group in sorted(groups.items()):
    values={route:{'median_us':statistics.median(windows),'window_medians_us':windows,
                   'minimum_us':min(windows),'maximum_us':max(windows)}
            for route,windows in group.items()}
    radiance=values['radiance_coupled_selector']['median_us']
    mc=values['megacapybara_walk_no_mass']['median_us']
    rows.append({'sequences':sequences,'sampled':sampled,'routes':values,
                 'mc_over_radiance_latency_ratio':mc/radiance,
                 'radiance_over_mc_latency_ratio':radiance/mc,
                 'standalone_pairs_radiance_equivalent':None})
report={'passed':True,'receipts':inputs,'production_plugin_sha256':next(iter(plugin_hashes)),
        'aggregation':'median of per-window medians, 4 counterbalanced windows per route per run',
        'sampling_caveat':'Matched mathematical softmax at T=1/top_p=1, not bitwise-identical samplers: Radiance FP64/53-bit RNG and bound 248-byte states; MC FP32/24-bit RNG and different outputs.',
        'results':rows}
a.out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
