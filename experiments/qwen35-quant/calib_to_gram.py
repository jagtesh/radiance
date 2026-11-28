"""calib_to_gram.py DIR -- the bf16 trunk's calibration files as the RADGRAM2 files libquant reads.

`radiance --calib-corpus` on qwen35_bf16 writes one safetensors file per linear input
(arch/common/rad_calib_full.h): `hessian_upper`, the packed upper triangle of H, and metadata naming
the checkpoint linears that read it. libquant's GPTQ reads `gram.r<rank>.<stem>.bin` (32-byte
RADGRAM2 header, then k*k f32 row-major; lq_hess.cpp), keyed by the converter's weight stem. Nothing
in the tree bridges the two, so every calibrated recipe fell back to round to nearest (2026-11-27).

This writes, for every file, the full symmetric H once as gram.r0.<stem>.bin for the first stem
that reads it and hard links for the others, then removes the source (tmpfs room). The stems are
Qwen3.5's (qwen35_fp8 / qwen35_w8a8 names); domain 0, as the bf16 trunk records.
"""
import glob, json, os, re, struct, sys
import numpy as np

STEM = {  # checkpoint linear suffix -> converter weight stem suffix
    "linear_attn.in_proj_qkv": "ssm_inz", "linear_attn.in_proj_z": "ssm_inz",
    "linear_attn.in_proj_a": "ssm_ab", "linear_attn.in_proj_b": "ssm_ab",
    "linear_attn.out_proj": "ssm_out",
    "self_attn.q_proj": "attn_qg", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate_up", "mlp.up_proj": "ffn_gate_up", "mlp.down_proj": "ffn_down",
}


def stems_of(linears):
    out = []
    for lin in linears.split(","):
        if lin == "lm_head":
            s = "output"
        else:
            m = re.match(r".*layers\.(\d+)\.(.+)$", lin)
            s = f"blk.{m.group(1)}.{STEM[m.group(2)]}"
        if s not in out:
            out.append(s)
    return out


d = sys.argv[1]
for path in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        meta = hdr["__metadata__"]
        k, rows = int(meta["k"]), int(meta["rows"])
        domain = int(meta.get("domain", 0))
        off = hdr["hessian_upper"]["data_offsets"]
        f.seek(8 + n + off[0])
        tri = np.frombuffer(f.read(off[1] - off[0]), dtype=np.float32)
    assert tri.size == k * (k + 1) // 2, path
    H = np.zeros((k, k), dtype=np.float32)
    iu = np.triu_indices(k)
    H[iu] = tri
    del tri
    H = H + np.triu(H, 1).T
    stems = stems_of(meta["linears"])
    first = os.path.join(d, f"gram.r0.{stems[0]}.bin")
    with open(first, "wb") as o:
        o.write(b"RADGRAM2" + struct.pack("<IIQII", k, 0, rows, domain, 0))
        o.write(np.ascontiguousarray(H).tobytes())
    del H
    for s in stems[1:]:
        p = os.path.join(d, f"gram.r0.{s}.bin")
        if os.path.exists(p):
            os.remove(p)
        os.link(first, p)
    os.remove(path)
    print(f"{os.path.basename(path)} -> {', '.join(stems)} (k {k})", flush=True)
