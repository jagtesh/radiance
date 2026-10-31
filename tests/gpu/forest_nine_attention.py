#!/usr/bin/env python3
"""Native ABI30 forest attention: serial-path, FP64 and sibling-isolation gates."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import numpy as np
from native_abi import NativeOps
from native_abi import Driver
from forest_nine_state import path

def i32(values):
    return np.asarray(values, dtype='<i4').tobytes()


def bf16(values):
    bits = np.asarray(values, dtype='<f4').view('<u4')
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype('<u2')


def bf_float(raw):
    return (np.frombuffer(raw, dtype='<u2').astype('<u4') << 16).view('<f4').astype(np.float64)


FP8 = np.asarray([((-1 if i & 128 else 1) *
                  ((i & 7) / 512 if (i & 0x78) == 0 else
                   (1 + (i & 7) / 8) * 2.0 ** (((i >> 3) & 15) - 7)))
                  for i in range(256)], dtype=np.float64)
FP8[127] = FP8[255] = np.nan


def pack_cache(records, bt, nblocks, H, fp8, fill=0):
    cache = np.full((nblocks, H, 16, 512), fill, dtype='u1' if fp8 else '<u2')
    for seq, row in enumerate(records):
        for tok in range(len(row)):
            cache[bt[seq, tok // 16], :, tok % 16, :] = row[tok]
    return cache.tobytes()
def error(got, ref):
    delta = got - ref
    assert np.isfinite(got).all(), 'nonfinite attention output'
    relative = float(np.linalg.norm(delta) / max(np.linalg.norm(ref), 1e-30))
    maximum = float(np.max(np.abs(delta)))
    # Declared before the run; same scale as existing approximate-f16 attention tests.
    assert relative < .006, ('relative L2', relative)
    assert np.all(np.abs(delta) <= .01 + .014 * np.abs(ref)), ('absolute error', maximum)
    return relative, maximum



def check(ops, prefix, parents, H, fp8, splits, q_scale=.5):
    rng=np.random.default_rng(9700+prefix);T=len(parents);qh=6*H
    maxb=(prefix+T+15)//16+1;blocks=maxb+3
    bt=rng.permutation(blocks)[:maxb].astype('<i4').reshape(1,maxb)
    if fp8:
        records=rng.integers(0,65,size=(prefix+T,H,512),dtype='u1')
        records|=rng.integers(0,2,size=records.shape,dtype='u1')<<7
    else:records=bf16(rng.normal(0,.6,size=(prefix+T,H,512)))
    q=bf16(rng.normal(0,q_scale,size=(T,qh,256)))
    kd=rng.uniform(.6,1.4,size=(1,H)).astype('<f4');vd=rng.uniform(.6,1.4,size=(1,H)).astype('<f4')
    def run(query, rec, ps=None):
        rows=len(query);raw=[query.tobytes(),pack_cache([rec],bt,blocks,H,fp8),bt.tobytes(),
            i32([len(rec)]),kd.tobytes(),vd.tobytes(),i32([0,rows]),b'\x91'*(rows*qh*256*2),
            i32(ps if ps is not None else [-1]*rows),b'\x91'*(rows*qh*splits*(256*2+8))]
        specs=[(0,3,[rows,qh,256]),(1,4 if fp8 else 3,[blocks,H,16,512]),(2,11,[1,maxb]),
            (3,11,[1]),(4,1,[1,H]),(5,1,[1,H]),(6,11,[2]),(7,3,[rows,qh,256])]
        if ps is not None:specs.append((8,11,[rows]))
        fn='r4d_rad_attn_'+('tree' if ps is not None else 'decode')+'_h256_'+('fp8' if fp8 else 'bf16')
        return ops.call(raw,specs,fn,{'q_len':rows,'splits':splits,'causal':1,'window':0},
                        writable=(7,9),scratch=9)[7]
    actual=run(q,records,parents);out=bf_float(actual).reshape(T,qh,256)
    decoded=FP8[records] if fp8 else bf_float(records.tobytes()).reshape(records.shape)
    qf=bf_float(q.tobytes()).reshape(q.shape);peak=0.;serial_exact=0
    for node in range(T):
        ancestors=path(parents,node);visible=list(range(prefix))+[prefix+j for j in ancestors]
        serial=run(q[node:node+1],records[visible])
        peak=max(peak,error(out[node],bf_float(serial).reshape(qh,256))[0])
        serial_exact += serial == actual[node*qh*256*2:(node+1)*qh*256*2]
        ref=[]
        for h in range(qh):
            kh=h//6;scores=decoded[visible,kh,:256]@qf[node,h]*(float(kd[0,kh])/16)
            p=np.exp(scores-max(scores));p/=sum(p)
            ref.append((p@decoded[visible,kh,256:])*float(vd[0,kh]))
        peak=max(peak,error(out[node],np.asarray(ref))[0])
        poisoned=records.copy();invisible=[j for j in range(prefix+T) if j not in visible]
        poisoned[invisible]=112 if fp8 else bf16([64.])[0]
        width=qh*256*2
        assert run(q,poisoned,parents)[node*width:(node+1)*width]==actual[node*width:(node+1)*width], 'sibling leak'
    # Report legacy packed-wave parity separately. Its lazy rescale can be
    # triggered by unrelated queries; the forest must match serial node laws
    # and sibling isolation instead. High-score fixtures expose this difference.
    chain=[-1]+list(range(T-1))
    packed_chain_exact=run(q,records,chain)==run(q,records)
    return {'prefix':prefix,'parents':parents,'heads':H,'fp8':bool(fp8),'splits':splits,
            'nodes':T,'peak_relative_l2':peak,'sibling_isolation_exact':True,'packed_chain_exact':packed_chain_exact,
            'serial_exact_nodes':serial_exact,'q_scale':q_scale}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--plugin',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    report={'passed':False,'scope':'native ABI30 attention callback; no complete-engine throughput','checks':[]};d=None
    try:
        with open('/tmp/radiance-gpu-experiments.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            d=Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'),hip_mode=True);ops=NativeOps(d,a.plugin.resolve())
            for fp8 in (0,1):
                report['checks'].append(check(ops,2028,[-1,0,1,2,3,4,5,6,2],4,fp8,16))
            report['passed']=True
    except BaseException as exc:report['error']=repr(exc);raise
    finally:
        if d:d.close()
        report['sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [a.plugin,Path(__file__),Path(__file__).with_name('native_abi.py'),
             Path('libr4d/r4d_attn_paged_h256_gqa6.hip'),Path('libr4d/r4d_attn_decode_h256_gqa6.hip')]}
        (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'cases':len(report['checks']),'nodes':sum(x['nodes'] for x in report['checks'])}))
if __name__=='__main__':main()
