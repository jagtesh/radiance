#!/usr/bin/env python3
"""pipeline.py LOG STEPS [LAYER...] -- the op sequence of a --profile-ops table, in declaration order.

Reads the last per-op table of LOG and prints, for each LAYER given (default: 3 = an attention layer,
4 = a delta-net layer of Qwen3.8-27B), every op between that layer's first weight and the next
layer's, by op id: calls a decode step (calls / STEPS), microseconds a call, its lane wait, the op,
its geometry, and the weight it reads. Then the ops outside the layers (embedding, head, drafter),
and totals: launches a step and device microseconds a step.
"""
import re, sys, collections
log, steps = sys.argv[1], float(sys.argv[2]); layers = [int(x) for x in sys.argv[3:]] or [3, 4]
lines = open(log, errors='replace').read().splitlines()
st = [i for i, l in enumerate(lines) if l.strip().startswith('calls') and 'op / geometry' in l][-1]
rows = []
for l in lines[st + 1:]:
    m = re.match(r'\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*(.*?)\s*#(\d+)\s*(\S*)\s*$', l)
    if not m:
        if l.strip().startswith('total'): break
        continue
    rows.append(dict(calls=int(m[1]), ms=float(m[2]), us=float(m[3]), site=m[4], wait=m[6], op=m[7],
                     geo=m[8], id=int(m[9]), w=m[10]))
rows.sort(key=lambda r: r['id'])
first = {}
for r in rows:
    m = re.match(r'blk\.(\d+)\.', r['w'])
    if m: first.setdefault(int(m[1]), r['id'])
def short(g):
    keep = [t for t in g.split() if re.match(r'(N|K|n|M|dtype|act|group|n_embd|heads?|head_dim|steps|nodes|top_k|R)=', t)]
    return ' '.join(keep)[:58]
def show(rs, title):
    print(f'\n== {title}: {len(rs)} ops, {sum(r["calls"] for r in rs)/steps:.1f} launches a step, '
          f'{sum(r["ms"] for r in rs)*1000/steps:.0f} us a step')
    for r in rs:
        print(f'  {r["calls"]/steps:5.2f}x {r["us"]:8.1f} us  wait {r["wait"]:>6}  {r["op"]:36s} {short(r["geo"]):58s} {re.sub(r"blk\.\d+\.", "", r["w"])}')
for L in layers:
    lo, hi = first[L], first.get(L + 1, 10**9)
    show([r for r in rows if lo <= r['id'] < hi], f'layer {L}')
lo, hi = min(first.values()), max(first.values())
last = max(first)
tail_lo = first[last]
nxt = [r['id'] for r in rows if r['id'] > tail_lo and not r['w'].startswith(f'blk.{last}.') and r['w']]
outside = [r for r in rows if r['id'] < lo or (nxt and r['id'] >= min(nxt))]
show([r for r in outside if r['calls'] / steps >= 0.5], 'outside the layers (embedding, head, drafter), ops run at least every other step')
by = collections.defaultdict(lambda: [0, 0.0])
for r in rows: by[r['op']][0] += r['calls']; by[r['op']][1] += r['ms']
print(f'\n== whole table: {sum(r["calls"] for r in rows)/steps:.0f} launches a step, {sum(r["ms"] for r in rows)*1000/steps/1000:.2f} ms of device time a step')
for k, (c, ms) in sorted(by.items(), key=lambda x: -x[1][1])[:24]:
    print(f'  {c/steps:7.1f}x a step {ms*1000/steps:8.0f} us a step {1000*ms/c:8.1f} us a call  {k}')
