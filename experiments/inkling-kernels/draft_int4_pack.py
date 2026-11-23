#!/usr/bin/env python3
"""Pack the drafter's projection matrices as block-scaled int4 for gemm_int4.

Reads mtp.safetensors and writes a safetensors file with, for each projection NAME:
  NAME.int4      [N, K/4] "BF16": the bytes are K/2 packed nibbles a row (value k in bits
                 4 * (k & 1) of byte k / 2, two's complement -7..7)
  NAME.int4_exp  [N, K/64] "BF16": the bytes are one int8 power-of-two exponent a 32 of K
rad-add takes bf16 and f32 only, so the planes are typed bf16 and hold these bytes as they are.

  draft_int4_pack.py mtp.safetensors out.safetensors
  build/bin/rad-add COPY.rad --add out.safetensors --set radiance.draft.int4=1
"""
import json, mmap, re, struct, sys
import numpy as np
src, dst = sys.argv[1], sys.argv[2]
f = open(src, 'rb'); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
hn, = struct.unpack_from('<Q', mm); d = json.loads(mm[8:8 + hn])
tensors = {}
for name, t in d.items():
    if not re.match(r'layers\.\d\.(mlp|self_attn)\..*proj.*\.weight$', name):
        continue
    n, k = t['shape']; a, b = t['data_offsets']
    w = (np.frombuffer(mm, '<u2', n * k, 8 + hn + a).astype(np.uint32) << 16).view(np.float32).reshape(n, k // 32, 32)
    mx = np.abs(w).max(axis=2, keepdims=True); mx[mx == 0] = 1
    e = np.ceil(np.log2(mx / 7)).astype(np.int32)
    q = np.clip(np.round(w / np.exp2(e)), -7, 7).astype(np.int8).reshape(n, k)
    packed = ((q[:, 0::2] & 15) | ((q[:, 1::2] & 15) << 4)).astype(np.uint8)
    tensors[name + '.int4'] = ([n, k // 4], packed.tobytes())
    tensors[name + '.int4_exp'] = ([n, k // 64], e.astype(np.int8).reshape(n, k // 32).tobytes())
header, off = {}, 0
for name, (shape, raw) in tensors.items():
    header[name] = dict(dtype='BF16', shape=shape, data_offsets=[off, off + len(raw)]); off += len(raw)
enc = json.dumps(header).encode(); enc += b' ' * (-len(enc) % 8)
with open(dst, 'wb') as out:
    out.write(struct.pack('<Q', len(enc))); out.write(enc)
    for _, raw in tensors.values():
        out.write(raw)
print(f'{len(tensors) // 2} projections, {off / 1e6:.0f} MB packed')
