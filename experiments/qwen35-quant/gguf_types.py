"""Block types in a GGUF: tensor count and GiB a type, and the vocabulary edges' types."""
import sys, collections
from gguf import GGUFReader
for path in sys.argv[1:]:
    r = GGUFReader(path)
    c, b = collections.Counter(), collections.Counter()
    for t in r.tensors:
        c[t.tensor_type.name] += 1
        b[t.tensor_type.name] += t.n_bytes
    n = sum(t.n_elements for t in r.tensors)
    print(f"== {path.split('/')[-1]}  {sum(b.values()) * 8 / n:.3f} bits/weight over {n / 1e9:.3f}B")
    for k, v in c.most_common():
        print(f"  {k:8s} {v:4d} tensors {b[k] / 2**30:6.2f} GiB")
    for t in r.tensors:
        if t.name in ("token_embd.weight", "output.weight"):
            print("  ", t.name, t.tensor_type.name)
