#!/usr/bin/env python3
"""Exercise native plugin KV and hidden-tap commit, including untouched-prefix bytes."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from native_abi import NativeOps
from tree_gdn_probe import path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'ptx-port'))
from driver_probe import Driver


def i32(v):return np.asarray(v,dtype='<i4').tobytes()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--plugin',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    report={'passed':False,'abi':29,'cases':[]};d=None
    try:
        with open('/tmp/radiance-gpu-experiments.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            d=Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'),hip_mode=True)
            ops=NativeOps(d,args.plugin.resolve());rng=np.random.default_rng(150)
            for parents in [[-1,0,1,2,3,4,5,5],[-1,0,0,0,0,0,0,0],[-1,0,1,0,3,2,5,4]]:
                N,H,T=2,4,16;cu=[0,8,16]
                # Random block addresses and boundary-crossing tails. Both sequences
                # share the logical depth, but no writable cache slots.
                bt=rng.permutation(14).reshape(2,7)
                slots=np.asarray([bt[s,(prefix+j)//16]*16+(prefix+j)%16
                                  for s,prefix in enumerate([15,31]) for j in range(8)],dtype='<i4')
                for dtype,dt in [(4,'u1'),(3,'<u2')]:
                    cache=rng.integers(0,256,size=(14,H,16,512),dtype=np.dtype(dt))
                    for leaf in range(8):
                        picks=[leaf,7-leaf];want=cache.copy()
                        for seq,pick in enumerate(picks):
                            selected=path(parents,pick)
                            for j,node in enumerate(selected):
                                src=int(slots[seq*8+node]);dst=int(slots[seq*8+j])
                                want[dst//16,:,dst%16,:]=cache[src//16,:,src%16,:]
                        raw=[cache.tobytes(),slots.tobytes(),i32(cu),i32(parents*2),i32(picks)]
                        specs=[(0,dtype,list(cache.shape)),(1,11,[T]),(2,11,[N+1]),(3,11,[T]),(4,11,[N])]
                        got=ops.call(raw,specs,'r4d_rad_forest_kv_pack',{'q_len':8},writable=(0,))
                        assert got[0]==want.tobytes(),'KV content or untouched prefix changed'
                        report['cases'].append({'kind':'kv','dtype':dtype,'parents':parents,'selected':picks,'exact':True})
                # Width and pitch differ: hidden taps are row slices of larger buffers.
                width,pitch=15360,15376
                hidden=rng.integers(0,65536,size=(T,pitch),dtype='<u2')
                for leaf in range(8):
                    picks=[leaf,7-leaf];want=hidden.copy()
                    for seq,pick in enumerate(picks):
                        selected=path(parents,pick)
                        want[seq*8:seq*8+len(selected),:width]=hidden[np.asarray(selected)+seq*8,:width]
                    raw=[hidden.tobytes(),i32(cu),i32(parents*2),i32(picks)]
                    specs=[(0,3,[T,width],[pitch,1]),(1,11,[N+1]),(2,11,[T]),(3,11,[N])]
                    got=ops.call(raw,specs,'r4d_rad_forest_rows_pack',{'q_len':8},writable=(0,))
                    assert got[0]==want.tobytes(),'hidden path, padding or rejected tail changed'
                    report['cases'].append({'kind':'hidden','parents':parents,'selected':picks,'exact':True})
                # Device metadata rejects a malformed row without partial writes.
                raw=[hidden.tobytes(),i32(cu),i32(parents*2),i32([-1,99])]
                assert ops.call(raw,specs,'r4d_rad_forest_rows_pack',{'q_len':8},writable=())==raw
                bad=parents.copy();bad[3]=3
                raw[2],raw[3]=i32(bad*2),i32([7,7])
                assert ops.call(raw,specs,'r4d_rad_forest_rows_pack',{'q_len':8},writable=())==raw
                invalid_specs=specs.copy();invalid_specs[0]=(0,1,[T,width],[pitch,1])
                ops.call(raw,invalid_specs,'r4d_rad_forest_rows_pack',{'q_len':8},expected=-1)
            report['passed']=True
    except BaseException as exc:
        report['error']=repr(exc);raise
    finally:
        if d:d.close()
        report['sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),args.plugin,Path(__file__).with_name('native_abi.py'),
             Path('libr4d/r4d_forest_pack.hip'),Path('libr4d/r4d_forest_path.h')] if p.exists()}
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'cases':len(report['cases'])}))
if __name__=='__main__':main()
