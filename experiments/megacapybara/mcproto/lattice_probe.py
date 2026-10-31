#!/usr/bin/env python3
"""Native-layout proposal lattice against the pinned pre-refactor recovered kernel.

Exercises BF16/FP32 feature storage, global-token remapping, padded row strides,
multiple sequences, unchanged inputs and guarded allocations. No serving claim.
"""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import numpy as np
from tree_attn_probe import Driver,bf16


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plugin',required=True,type=Path)
    ap.add_argument('--reference',required=True,type=Path)
    ap.add_argument('--recovered',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[3]
    files=[args.plugin,args.reference,args.recovered,Path(__file__),Path(__file__).with_suffix('.hip'),
           root/'experiments/megacapybara/ptx-port/selector_pairs_body.hpp']
    report={'passed':False,'scope':__doc__,'checks':[],
            'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    driver=None
    try:
        driver=Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'),hip_mode=True)
        report['device']=driver.name
        native=c.CDLL(str(args.plugin.resolve()));reference=c.CDLL(str(args.reference.resolve()))
        recovered=c.CDLL(str(args.recovered.resolve()))
        native.mc_native_pairs_launch.argtypes=[c.POINTER(c.c_uint64)]+[c.c_int]*7+[c.c_void_p]
        reference.mc_pairs_launch.argtypes=[c.POINTER(c.c_uint64),c.c_uint,c.c_void_p]
        recovered.mc_pairs_launch.argtypes=reference.mc_pairs_launch.argtypes
        def run(raw,geometry,is_native,shared=False):
            begin=len(driver.allocations)
            try:
                ptr=[driver.allocate(v) for v in raw]
                carrier=(c.c_uint64*8)(*(p.value for p in ptr))
                rc=(native.mc_native_pairs_launch(carrier,*geometry,None) if is_native else
                    (recovered if shared else reference).mc_pairs_launch(carrier,geometry[0],None))
                assert rc==0,rc
                driver.call('cuCtxSynchronize')
                result=[driver.read_checked(p) for p in ptr]
                for i in range(8):
                    if i not in ((6,7) if is_native else (7,)):assert raw[i]==result[i],('input mutation',i)
                return result
            finally:
                while len(driver.allocations)>begin:
                    p,_,_=driver.allocations.pop();driver.call('cuMemFree_v2',p)
        for N,cld,hld,astride in ((1,16,256,1),(3,32,272,8)):
            for f32 in (0,1):
                for seed in (37,151):
                    rng=np.random.default_rng(seed);V=257;steps=7
                    mapping=rng.permutation(V).astype('<i4')
                    ids=np.stack([rng.choice(V,16,replace=False) for _ in range(N*steps)]).astype('<i4')
                    unary=rng.normal(0,1,size=(N*steps,16)).astype('<f4')
                    pred=bf16(rng.normal(0,.25,size=(V,256)))
                    succ=bf16(rng.normal(0,.25,size=(V,256)))
                    native_succ=np.empty_like(succ);native_succ[mapping]=succ
                    features=rng.normal(0,.5,size=(N*steps,256)).astype('<f4')
                    if not f32:features=(bf16(features).astype('<u4')<<16).view('<f4')
                    hp=np.zeros((N*steps,hld),dtype='<f4' if f32 else '<u2')
                    hp[:,:256]=features if f32 else bf16(features)
                    old_hp=np.zeros((N,8,256),dtype='<f4');old_hp[:,1:,:]=features.reshape(N,7,256)
                    padded_ids=np.full((N*steps,cld),-991,dtype='<i4');padded_ids[:,:16]=mapping[ids]
                    padded_unary=np.zeros((N*steps,cld),dtype='<f4');padded_unary[:,:16]=unary
                    anchors=rng.integers(0,V,size=N,dtype='<i4')
                    native_anchors=np.full(N*astride,-991,dtype='<i4');native_anchors[::astride]=anchors
                    sentinel=b'\x91'*(N*7*256*4)
                    old=[unary.tobytes(),ids.tobytes(),old_hp.tobytes(),pred.tobytes(),succ.tobytes(),
                         mapping.tobytes(),anchors.tobytes(),sentinel]
                    new=[padded_ids.tobytes(),padded_unary.tobytes(),hp.tobytes(),native_anchors.tobytes(),
                         pred.tobytes(),native_succ.tobytes(),sentinel,b'\x91'*(N*4)]
                    expected=run(old,(N,),False)[7]
                    assert run(old,(N,),False,shared=True)[7]==expected,'shared recovered arithmetic changed'
                    geometry=(N,steps,V,cld,hld,f32,astride)
                    actual=run(new,geometry,True)
                    assert actual[6]==expected,('lattice mismatch',N,f32,seed)
                    assert actual[7]==bytes(N*4)
                    invalid=0
                    for kind in ('anchor','candidate'):
                        bad=new.copy()
                        if kind=='anchor':
                            bad_anchors=native_anchors.copy();bad_anchors[::astride]=-1;bad[3]=bad_anchors.tobytes()
                        else:
                            bad_ids=padded_ids.copy()
                            for s in range(N):bad_ids[s*steps,0]=V
                            bad[0]=bad_ids.tobytes()
                        got=run(bad,geometry,True)
                        assert np.all(np.frombuffer(got[7],dtype='<i4')==1)
                        invalid+=1
                    report['checks'].append({'sequences':N,'feature_dtype':'f32' if f32 else 'bf16',
                        'candidate_stride':cld,'feature_stride':hld,'anchor_stride':astride,
                        'seed':seed,'written_scores':N*(16+6*256),'exact':True,'invalid_cases':invalid})
        report['passed']=True
    except BaseException as exc:
        report['error']=str(exc);raise
    finally:
        if driver:driver.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'fixtures':len(report['checks']),
                      'written_scores':sum(x['written_scores'] for x in report['checks'])}))


if __name__=='__main__':main()
