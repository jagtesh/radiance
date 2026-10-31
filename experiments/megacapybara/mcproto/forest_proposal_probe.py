#!/usr/bin/env python3
"""Core greedy forest proposal against the previously tested native lattice adapter."""
import argparse,ctypes as c,fcntl,hashlib,json
from pathlib import Path
import numpy as np
from tree_attn_probe import Driver,bf16,i32
class Args(c.Structure):
    _fields_=[(x,c.c_void_p) for x in ('ids','unary','hp','anchor','pred','succ','lattice','status','output','parents')]+[(x,c.c_int) for x in ('vocab','cand_ld','hp_ld','hp_f32')]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plugin',required=True,type=Path);ap.add_argument('--reference',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    report={'passed':False,'checks':[]};d=None
    try:
        with open('/tmp/radiance-gpu-experiments.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            d=Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'),hip_mode=True)
            lib=c.CDLL(str(a.plugin.resolve()));ref=c.CDLL(str(a.reference.resolve()))
            lib.rad_forest_proposal_launch.argtypes=[c.POINTER(Args),c.c_void_p]
            ref.mc_native_pairs_launch.argtypes=[c.POINTER(c.c_uint64)]+[c.c_int]*7+[c.c_void_p]
            for f32 in (0,1):
                for pitch in (16,32):
                    for seed in (37,151,9700):
                        rng=np.random.default_rng(seed);V=257
                        ids=np.full((7,pitch),-1,dtype='<i4');ids[:,:16]=np.stack([rng.choice(V,16,replace=False) for _ in range(7)])
                        unary=rng.normal(size=(7,pitch)).astype('<f4');features=rng.normal(size=(7,256)).astype('<f4')
                        hp=features if f32 else bf16(features)
                        pred=bf16(rng.normal(0,.25,size=(V,256)));succ=bf16(rng.normal(0,.25,size=(V,256)))
                        raw=[ids.tobytes(),unary.tobytes(),hp.tobytes(),i32([17]),pred.tobytes(),succ.tobytes(),b'\x91'*(7*256*4),i32([99]),i32([-99]*7),i32([-99]*8)]
                        ptr=[d.allocate(x) for x in raw]
                        args=Args(*(p.value for p in ptr),V,pitch,256,f32)
                        assert lib.rad_forest_proposal_launch(c.byref(args),None)==0
                        d.call('cuCtxSynchronize');got=[d.read_checked(p) for p in ptr]
                        for j in range(6):assert got[j]==raw[j],('mutated input',j)
                        assert got[7]==i32([0]);assert got[9]==i32([-1,0,1,2,3,4,5,5])
                        expected_lattice=d.allocate(raw[6]);expected_status=d.allocate(raw[7])
                        pp=(c.c_uint64*8)(*(p.value for p in ptr[:6]),expected_lattice.value,expected_status.value)
                        assert ref.mc_native_pairs_launch(pp,1,7,V,pitch,256,f32,1,None)==0
                        d.call('cuCtxSynchronize');assert d.read_checked(expected_lattice)==got[6],'lattice adapter mismatch'
                        scores=np.frombuffer(got[6],dtype='<f4').reshape(7,16,16);previous=0;expected=[]
                        for p in range(6):
                            order=sorted(range(16),key=lambda j:(-float(scores[p,previous,j]),int(ids[p,j])))
                            expected.append(int(ids[p,order[0]]));previous=order[0]
                        expected.append(int(ids[5,order[1]]));assert got[8]==i32(expected)
                        report['checks'].append({'fp32':bool(f32),'pitch':pitch,'seed':seed,'lattice_exact':True,'tree_exact':True})
                        while d.allocations:
                            p,_,_=d.allocations.pop();d.call('cuMemFree_v2',p)
            report['passed']=True
    except BaseException as e:report['error']=repr(e);raise
    finally:
        if d:d.close()
        report['sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [a.plugin,a.reference,Path(__file__),Path('core/sched/forest_proposal.hip'),Path('core/sched/forest_proposal.h')]}
        (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'cases':len(report['checks'])}))
if __name__=='__main__':main()
