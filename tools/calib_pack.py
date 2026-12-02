#!/usr/bin/env python3
"""calib_pack.py SRC DST -- a dense bf16 trunk's calibration files as libquant's packed Grams.

`radiance --calib-corpus ... --calib-dir SRC` on qwen35_bf16 writes one safetensors file per linear
input (arch/common/rad_calib_full.h): `hessian_upper`, f32 [k(k+1)/2], the packed upper triangle of
H, with metadata `k`, `rows` and `linears` (the checkpoint linears that read it). libquant reads
`gram.r<rank>.<stem>.bin` keyed by the converter's weight stem (lq_hess.cpp). This writes each file
as `DST/gram.r0.<stem>.bin` with the 32-byte "RADGRAMP" header (k, rank 0, rows, domain 0) over the
same packed triangle, unchanged, for the first stem that reads it, and hard links for the others;
then removes the source file. Half the bytes of the square RADGRAM2 form that
experiments/qwen35-quant/calib_to_gram.py writes (Qwen3.8-27B: 50 GB against 100 GB).

Stems are Qwen3.5 / Qwen3.8's (the qwen35_fp8 / qwen35_w8a8 names). A staged recording
(`--calib-layers LO:HI`, several runs) can be packed after each run into one DST.
"""
import glob, json, os, re, struct, sys

STEM = {  # checkpoint linear suffix -> converter weight stem suffix
    "linear_attn.in_proj_qkv": "ssm_inz", "linear_attn.in_proj_z": "ssm_inz",
    "linear_attn.in_proj_a": "ssm_ab", "linear_attn.in_proj_b": "ssm_ab",
    "linear_attn.out_proj": "ssm_out",
    "self_attn.q_proj": "attn_qg", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate_up", "mlp.up_proj": "ffn_gate_up", "mlp.down_proj": "ffn_down",
}
# qwen35_fp8's int8 sites name the mixer for its input: every linear that reads it.
MIXER = {"self_attn": ["attn_qg", "attn_k", "attn_v"], "linear_attn": ["ssm_inz", "ssm_ab"]}


def stems_of(linears):
    out = []
    for lin in linears.split(","):
        if lin.endswith("lm_head"):
            s = "output"
        else:
            m = re.match(r".*layers\.(\d+)\.(.+)$", lin)
            for t in MIXER.get(m.group(2), [STEM[m.group(2)]] if m.group(2) in STEM else []):
                s = f"blk.{m.group(1)}.{t}"
                if s not in out:
                    out.append(s)
            if m.group(2) not in MIXER and m.group(2) not in STEM:
                sys.exit(f"calib_pack: no converter stem for '{lin}'")
            continue
        if s not in out:
            out.append(s)
    return out


def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    n = 0
    for path in sorted(glob.glob(os.path.join(src, "*.safetensors"))):
        with open(path, "rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hl))
            meta = hdr["__metadata__"]
            k, rows = int(meta["k"]), int(meta["rows"])
            off = hdr["hessian_upper"]["data_offsets"]
            if hdr["hessian_upper"]["dtype"] != "F32" or off[1] - off[0] != 4 * k * (k + 1) // 2:
                sys.exit(f"{path}: hessian_upper is not f32 [k(k+1)/2] for k={k}")
            if int(meta.get("domain", 0)) != 0:
                sys.exit(f"{path}: domain {meta['domain']}; this bridge writes domain 0 only")
            stems = stems_of(meta["linears"])
            first = os.path.join(dst, f"gram.r0.{stems[0]}.bin")
            tmp = first + ".tmp"
            with open(tmp, "wb") as o:
                o.write(b"RADGRAMP" + struct.pack("<IIQII", k, 0, rows, 0, 0))
                f.seek(8 + hl + off[0])
                left = off[1] - off[0]
                while left:
                    b = f.read(min(left, 64 << 20))
                    if not b:
                        sys.exit(f"{path}: short")
                    o.write(b)
                    left -= len(b)
            os.replace(tmp, first)
        for s in stems[1:]:
            p = os.path.join(dst, f"gram.r0.{s}.bin")
            if os.path.exists(p):
                os.unlink(p)
            os.link(first, p)
        os.unlink(path)
        n += 1
        print(f"{os.path.basename(path)} -> {', '.join(stems)} (k {k}, rows {rows})", flush=True)
    print(f"{n} files packed into {dst}")


if __name__ == "__main__":
    main()
