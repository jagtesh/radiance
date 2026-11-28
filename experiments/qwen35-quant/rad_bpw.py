"""rad_bpw.py RAD... -- bits per weight of a fork container on the GGUF files' footing.

GGUF bpw here is all tensor bytes over all tensor elements of a text-only file whose tied embedding
is stored once (gguf_types.py). For a container: the text model's bytes, *including* any separate
lm_head copy the recipe stored (output.weight / output.k<B>), over the text model's unique elements
(the head's rows are the embedding's, so they are not counted again). The vision tower (v.*), the
MTP block (blk.N for N >= n_layers) and mtp.* are left out, as the GGUF files leave them out.
Reads `rad-info -v`.
"""
import re, subprocess, sys

UNIT = {"B": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}
RADINFO = "/opt/radiance/build/bin/rad-info"

for path in sys.argv[1:]:
    out = subprocess.run([RADINFO, "-v", path], capture_output=True, text=True).stdout
    n_layers = int(re.search(r"^\s*n_layers\s+(\d+)", out, re.M).group(1))
    byt = elem = head_b = 0
    for line in out.splitlines():
        m = re.match(r"\s+(\S+)\s+(\S+)\s+([\dx]+)\s+([\d.]+) (B|KiB|MiB|GiB)\s+@\d+", line)
        if not m:
            continue
        name, shape, size = m.group(1), m.group(3), float(m.group(4)) * UNIT[m.group(5)]
        if name.startswith(("v.", "mtp.")):
            continue
        b = re.match(r"blk\.(\d+)\.", name)
        if b and int(b.group(1)) >= n_layers:
            continue
        n = 1
        for d in shape.split("x"):
            n *= int(d)
        byt += size
        if name.startswith("output.") and name != "output_norm.weight" and not name.endswith((".ids", ".vrow")):
            head_b += size            # a separate head copy: its bytes count, its elements do not
            continue
        if name.endswith((".ids", ".vrow")):
            continue
        elem += n
    print(f"{path.split('/')[-1]}: {byt * 8 / elem:.3f} bits/weight over {elem / 1e9:.3f}B elements "
          f"({byt / 2**30:.2f} GiB text, of which head copy {head_b / 2**30:.2f} GiB)")
