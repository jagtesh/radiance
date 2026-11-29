"""fixed_cost.py RESULT.json ... -- a request's time at 512 and 2048 prompt tokens as a per-token
slope and a fixed part (the same arithmetic as docs/KERNEL_CONVERGENCE.md)."""
import json, sys
for f in sys.argv[1:]:
    r = json.load(open(f)); p = {x["n"]: x["median_tok_s"] for x in r["prefill"]}
    a, b = 512 / p[512] * 1000, 2048 / p[2048] * 1000
    s = (b - a) / 1536
    print(f"{f.split('/')[-1]:44s} 512: {a:6.1f} ms  2048: {b:6.1f} ms  slope {s*1000:5.1f} us/token  fixed {a - 512*s:5.1f} ms")
