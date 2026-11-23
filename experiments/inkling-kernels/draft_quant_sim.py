"""Round the drafter's weights, in place in a copy of the archive, to the values a narrower
format would hold. Storage stays bf16: this measures what the format costs in accepted drafts.
usage: dq_patch.py ARCHIVE SCHEME [all]   SCHEME: none | fp8 | mxfp4 | mxint4 ; 'all' adds fold + rnn_proj"""
import sys, json, struct, mmap, re
import numpy as np
sys.path.insert(0, '/opt/radiance/tools')
from rad_pack_m2xfp4 import RadFile
path, scheme = sys.argv[1], sys.argv[2]
more = len(sys.argv) > 3
SRC = '/opt/radiance/models/inkling-2-mini/source/mtp.safetensors'
def f32(b): return (b.astype(np.uint32) << 16).view(np.float32)
def bf16(v):
    w = v.astype(np.float32).view(np.uint32)
    return ((w + 0x7fff + ((w >> 16) & 1)) >> 16).astype('<u2')
def blocks(w):                       # rows x K -> rows x K/32 x 32
    n, k = w.shape; assert k % 32 == 0
    return w.reshape(n, k // 32, 32)
def q(w):
    if scheme == 'none': return w
    if scheme == 'fp8':              # 1+3 mantissa bits at the value's own exponent
        m, e = np.frexp(w); return np.ldexp(np.round(m * 16) / 16, e)
    b = blocks(w); mx = np.abs(b).max(axis=2, keepdims=True); mx[mx == 0] = 1
    if scheme == 'mxint4':           # block of 32, power-of-two scale, integers -7..7
        s = np.exp2(np.ceil(np.log2(mx / 7)))
        return (np.clip(np.round(b / s), -7, 7) * s).reshape(w.shape)
    if scheme == 'mxfp4':            # block of 32, power-of-two scale, E2M1 magnitudes
        s = np.exp2(np.floor(np.log2(mx)) - 2)
        grid = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
        a = np.abs(b) / s
        idx = np.abs(a[..., None] - grid).argmin(axis=-1)
        return (np.sign(b) * grid[idx] * s).reshape(w.shape)
    raise SystemExit('scheme?')
ar = RadFile(path)
todo = []
for i in range(ar.dir_count):
    e = ar.entry(i); n = e['name']
    if re.match(r'layers\.\d\.(mlp|self_attn)\..*proj.*\.weight$', n) or (more and n in ('markov_head.rnn_proj.weight', 'markov_head.fold.weight')):
        todo.append((n, e['shape'], ar.plane(e, 0)))
ar.close()
with open(SRC, 'rb') as f:
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    hn, = struct.unpack_from('<Q', mm); d = json.loads(mm[8:8 + hn])
    out = open(path, 'r+b'); tot = 0; err = 0.0; nrm = 0.0
    for n, shape, (off, nb) in todo:
        if n in d:
            a, b = d[n]['data_offsets']; assert b - a == nb, n
            w = f32(np.frombuffer(mm, '<u2', nb // 2, 8 + hn + a)).reshape(shape)
        else:                        # the derived fold table: only in the archive, so 'none' cannot restore it
            if scheme == 'none': continue
            out.seek(off); w = f32(np.frombuffer(out.read(nb), '<u2')).reshape(shape)
        wq = q(w.astype(np.float32))
        err += float(((wq - w) ** 2).sum()); nrm += float((w ** 2).sum())
        out.seek(off); out.write(bf16(wq).tobytes()); tot += nb
    out.close()
print(f'{scheme}: {len(todo)} tensors, {tot/1e6:.0f} MB rewritten, relative rms error {np.sqrt(err/max(nrm,1e-30)):.4f}')
