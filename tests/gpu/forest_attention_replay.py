#!/usr/bin/env python3
"""Replay one captured serving attention call through tree, packed and serial routes."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import numpy as np
from native_abi import Driver, NativeOps
from forest_nine_attention import bf_float, FP8, i32


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--capture',type=Path,required=True)
    ap.add_argument('--plugin',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();meta=json.loads((a.capture/'shape.json').read_text())
    T,H,Q,B,S=map(meta.get,['rows','kv_heads','query_heads','blocks','splits'])
    prefix=meta['context']-T
    q=np.frombuffer((a.capture/'q.bin').read_bytes(),dtype='<u2').reshape(T,Q,256)
    cache=(a.capture/'kv.bin').read_bytes();kd=(a.capture/'kd.bin').read_bytes();vd=(a.capture/'vd.bin').read_bytes()
    parents=np.frombuffer((a.capture/'parents.bin').read_bytes(),dtype='<i4').tolist()
    assert parents[:8]==[-1,0,1,2,3,4,5,6]
    report={'shape':meta,'comparisons':[]};d=None
    def compare(x,y):
        return {'exact':bool(np.array_equal(x,y)), 'relative_l2':float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-30)),
                'maximum_absolute':float(np.max(np.abs(x-y))), 'different_elements':int(np.count_nonzero(x!=y))}
    try:
        with open('/tmp/radiance-gpu-experiments.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            d=Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'),hip_mode=True);ops=NativeOps(d,a.plugin.resolve())
            def run(query,ctx,tree=False):
                rows=len(query)
                raw=[query.tobytes(),cache,i32(range(B)),i32([ctx]),kd,vd,i32([0,rows]),
                     bytes(rows*Q*256*2),i32(parents),bytes(rows*Q*S*(256*2+8))]
                specs=[(0,3,[rows,Q,256]),(1,4,[B,H,16,512]),(2,11,[1,B]),(3,11,[1]),
                       (4,1,[1,H]),(5,1,[1,H]),(6,11,[2]),(7,3,[rows,Q,256])]
                if tree:specs.append((8,11,[rows]))
                result=ops.call(raw,specs,'r4d_rad_attn_'+('tree' if tree else 'decode')+'_h256_fp8',
                    {'q_len':rows,'splits':S,'causal':1,'window':0},writable=(7,9),scratch=9)
                return bf_float(result[7]).reshape(rows,Q,256)
            tree=run(q,meta['context'],True);packed=run(q[:8],prefix+8)
            records=np.frombuffer(cache,dtype='u1').reshape(B,H,16,512).transpose(0,2,1,3).reshape(B*16,H,512)
            kv=FP8[records];qf=bf_float(q.tobytes()).reshape(T,Q,256)
            kscale=np.frombuffer(kd,dtype='<f4');vscale=np.frombuffer(vd,dtype='<f4')
            for node in [0,1]:
                serial=run(q[node:node+1],prefix+node+1)[0];ref=[]
                for h in range(Q):
                    scores=kv[:prefix+node+1,h//6,:256]@qf[node,h]*(kscale[h//6]/16)
                    p=np.exp(scores-max(scores));p/=sum(p)
                    ref.append((p@kv[:prefix+node+1,h//6,256:])*vscale[h//6])
                ref=np.asarray(ref)
                report['comparisons'].append({'node':node,'tree_vs_packed':compare(tree[node],packed[node]),
                    'tree_vs_serial':compare(tree[node],serial),'packed_vs_serial':compare(packed[node],serial),
                    'tree_vs_fp64':compare(tree[node],ref),'packed_vs_fp64':compare(packed[node],ref),
                    'serial_vs_fp64':compare(serial,ref)})
    finally:
        if d:d.close()
    report['sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [a.plugin,Path(__file__),*sorted(a.capture.glob('*'))] if p.is_file()}
    a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report['comparisons'],indent=2))
if __name__=='__main__':main()
