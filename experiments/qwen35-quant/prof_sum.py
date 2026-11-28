"""prof_sum.py LOG -- the last --profile-ops table of LOG summed by op name (and by weight role)."""
import re, sys, collections
lines = open(sys.argv[1]).read().splitlines()
starts = [i for i, l in enumerate(lines) if l.strip().startswith("calls") and "op / geometry" in l]
tab = []
for l in lines[starts[-1] + 1:]:
    if l.strip().startswith("total"): break
    m = re.match(r"\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*(.*)", l)
    if m: tab.append((int(m[1]), float(m[2]), m[7], m[8]))
by = collections.defaultdict(lambda: [0, 0.0]); role = collections.defaultdict(lambda: [0, 0.0])
for calls, ms, op, rest in tab:
    by[op][0] += calls; by[op][1] += ms
    w = re.search(r"(blk\.\d+\.)?([a-z_0-9.]+)\.weight", rest)
    if op.startswith("gemm") or op.startswith("logits") or op.startswith("embed"):
        k = f"{op} {re.sub(r'blk\.\d+\.', '', w[0]) if w else '?'}"
        role[k][0] += calls; role[k][1] += ms
tot = sum(v[1] for v in by.values())
print(f"total {tot:.1f} ms")
for k, (c, ms) in sorted(by.items(), key=lambda x: -x[1][1])[:16]:
    print(f"{ms:9.1f} ms {100*ms/tot:5.1f}% {c:7d} calls {1000*ms/max(c,1):8.1f} us  {k}")
print("-- GEMMs by weight")
for k, (c, ms) in sorted(role.items(), key=lambda x: -x[1][1])[:16]:
    print(f"{ms:9.1f} ms {100*ms/tot:5.1f}% {c:7d} calls {1000*ms/max(c,1):8.1f} us  {k}")
