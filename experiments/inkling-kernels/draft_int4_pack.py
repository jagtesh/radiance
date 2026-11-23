#!/usr/bin/env python3
"""Pack the drafter's matrices as block-scaled int4 for gemm_int4.

For each projection NAME of mtp.safetensors (and, with --unembed, the first --vocab rows of the
target's output table, for the draft's base scores) it writes
  NAME.i4   U8 [N, K/2]   packed nibbles: value k in bits 4 * (k & 1) of byte k / 2, -7..7
  NAME.i4e  I8 [N, K/32]  a power-of-two exponent a 32 of K

  draft_int4_pack.py mtp.safetensors out.safetensors [--unembed model.safetensors --vocab 200058]
  build/bin/rad-add COPY.rad --add out.safetensors --set radiance.draft.int4=2 [--set radiance.draft.head_int4=1]
"""
import argparse, json, mmap, re, struct
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('mtp'); ap.add_argument('out'); ap.add_argument('--unembed'); ap.add_argument('--vocab', type=int, default=200058)
args = ap.parse_args()

def directory(path):
    f = open(path, 'rb'); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    hn, = struct.unpack_from('<Q', mm)
    return mm, 8 + hn, json.loads(mm[8:8 + hn])

def pack(mm, base, t, rows=None):
    n, k = t['shape']; n = rows or n
    codes, exps = [], []
    for r0 in range(0, n, 8192):                        # in pieces: the output table is 460 M values
        r1 = min(n, r0 + 8192)
        w = (np.frombuffer(mm, '<u2', (r1 - r0) * k, base + t['data_offsets'][0] + 2 * r0 * k)
             .astype(np.uint32) << 16).view(np.float32).reshape(r1 - r0, k // 32, 32)
        mx = np.abs(w).max(axis=2, keepdims=True); mx[mx == 0] = 1
        e = np.ceil(np.log2(mx / 7)).astype(np.int32)
        q = np.clip(np.round(w / np.exp2(e)), -7, 7).astype(np.int8).reshape(r1 - r0, k)
        codes.append(((q[:, 0::2] & 15) | ((q[:, 1::2] & 15) << 4)).astype(np.uint8).tobytes())
        exps.append(e.astype(np.int8).reshape(r1 - r0, k // 32).tobytes())
    return ('U8', [n, k // 2], b''.join(codes)), ('I8', [n, k // 32], b''.join(exps))

tensors = {}
mm, base, d = directory(args.mtp)
for name, t in d.items():
    if re.match(r'layers\.\d\.(mlp|self_attn)\..*proj.*\.weight$', name):
        tensors[name + '.i4'], tensors[name + '.i4e'] = pack(mm, base, t)
if args.unembed:
    mm, base, d = directory(args.unembed)
    name = 'model.llm.unembed.weight'
    tensors[name + '.i4'], tensors[name + '.i4e'] = pack(mm, base, d[name], args.vocab)
header, off = {}, 0
for name, (dt, shape, raw) in tensors.items():
    header[name] = dict(dtype=dt, shape=shape, data_offsets=[off, off + len(raw)]); off += len(raw)
enc = json.dumps(header).encode(); enc += b' ' * (-len(enc) % 8)
with open(args.out, 'wb') as out:
    out.write(struct.pack('<Q', len(enc))); out.write(enc)
    for _, _, raw in tensors.values():
        out.write(raw)
print(f'{len(tensors) // 2} matrices, {off / 1e6:.0f} MB packed')
