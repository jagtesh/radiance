#!/usr/bin/env python3
"""Guarded AMD execution of FP16 instruction lowering against an independent matrix oracle."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path

import numpy as np
from driver_probe import Driver
from lower_f16 import lower, OPCODE


def kernel(stages,alias):
    lines=['.version 9.0','.target sm_120a','.address_size 64',
      '.visible .entry tf32_test(.param .u64 A,.param .u64 B,.param .u64 C,.param .u64 D){',
      '.reg .b64 %ap,%bp,%cp,%dp,%off,%warp,%tmp;',
      '.reg .b32 %thread,%cta,%blocksize,%idx; .reg .b32 %a<4>; .reg .b32 %b<2>;','.reg .f32 %c<4>; .reg .f32 %d<4>;',
      'ld.param.u64 %ap,[A];','ld.param.u64 %bp,[B];','ld.param.u64 %cp,[C];','ld.param.u64 %dp,[D];',
      'mov.u32 %thread,%tid.x;','mov.u32 %cta,%ctaid.x;','mov.u32 %blocksize,%ntid.x;',
      'mad.lo.u32 %idx,%cta,%blocksize,%thread;','cvt.u64.u32 %tmp,%idx;','shr.u64 %warp,%tmp,5;',
      'and.b64 %tmp,%tmp,31;','mul.lo.u64 %off,%tmp,16;',
      'mad.lo.u64 %off,%warp,512,%off;','add.u64 %cp,%cp,%off;','add.u64 %dp,%dp,%off;']
    lines += [f'ld.global.f32 %c{i},[%cp+{i*4}];' for i in range(4)]
    dest='c' if alias else 'd'
    for stage in range(stages):
        lines += ['and.b32 %thread,%idx,31;','mul.wide.u32 %off,%thread,16;',f'mad.lo.u64 %tmp,%warp,{stages*512},%off;',
                  f'add.u64 %tmp,%tmp,{stage*512};','add.u64 %tmp,%ap,%tmp;']
        lines += [f'ld.global.u32 %a{i},[%tmp+{i*4}];' for i in range(4)]
        lines += ['mul.wide.u32 %off,%thread,8;',f'mad.lo.u64 %tmp,%warp,{stages*256},%off;',
                  f'add.u64 %tmp,%tmp,{stage*256};','add.u64 %tmp,%bp,%tmp;']
        lines += [f'ld.global.u32 %b{i},[%tmp+{i*4}];' for i in range(2)]
        lines += [OPCODE+' {'+','.join(f'%{dest}{i}' for i in range(4))+'}, {'+','.join(f'%a{i}' for i in range(4))+'}, {%b0,%b1}, {'+','.join(f'%c{i}' for i in range(4))+'};']
        if not alias:lines += [f'mov.f32 %c{i},%d{i};' for i in range(4)]
    lines += [f'st.global.f32 [%dp+{i*4}],%c{i};' for i in range(4)]
    return '\n'.join(lines+['ret;','}'])


def fragments(a,b,acc):
    W,S=a.shape[:2];af=np.empty((W,S,32,4),dtype='<f4');bf=np.empty((W,S,32,2),dtype='<f4');cf=np.empty((W,32,4),dtype='<f4')
    for lane in range(32):
        g,t=divmod(lane,4)
        for word in range(4):
            row=g+8*(word%2);k=(word//2)*8+t*2
            pair=a[:,:,row,k:k+2].astype('<f2').view('<u2')
            af[:,:,lane,word]=(pair[:,:,0].astype('<u4')|(pair[:,:,1].astype('<u4')<<16)).view('<f4')
        for word in range(2):
            k=word*8+t*2;pair=b[:,:,k:k+2,g].astype('<f2').copy().view('<u2')
            bf[:,:,lane,word]=(pair[:,:,0].astype('<u4')|(pair[:,:,1].astype('<u4')<<16)).view('<f4')
        cf[:,lane,:]=np.stack([acc[:,g,t*2],acc[:,g,t*2+1],acc[:,g+8,t*2],acc[:,g+8,t*2+1]],axis=-1)
    return af,bf,cf


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--zluda',type=Path,default=Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so'));args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    report={'passed':False,'checks':[],'scope':'Changed PTX, finite FP16 operands; scalar lane mapping and serial FP32 FMA oracle, no NVIDIA MMA execution comparison',
            'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('lower_f16.py'),args.zluda)}}
    d=None
    try:
        d=Driver(args.zluda);report['device']=d.name;rng=np.random.default_rng(3101167)
        for stages in (1,2,9):
            for alias in (False,True):
                source=kernel(stages,alias);lowered,count=lower(source);assert count==stages
                path=args.out/f'stages-{stages}-alias-{int(alias)}.ptx';path.write_text(lowered)
                fn,_=d.module(lowered.encode(),'tf32_test')
                for block,grid in ((32,1),(128,2),(256,1)):
                    W=block*grid//32
                    for family in ('dyadic','random_fp16','cancellation'):
                        a=rng.integers(-32,33,(W,stages,16,16)).astype('<f4')/16
                        b=rng.integers(-32,33,(W,stages,16,8)).astype('<f4')/16
                        acc=rng.integers(-32,33,(W,16,8)).astype('<f4')/16
                        if family=='random_fp16':
                            a=rng.normal(size=a.shape).astype('<f4');b=rng.normal(size=b.shape).astype('<f4')
                            a=a.astype('<f2').astype('<f4');b=b.astype('<f2').astype('<f4')
                        if family=='cancellation':
                            a[:]=np.where(np.arange(16)%2,1024.,-1024.);b[:]=1.;acc[:]=.125
                        af,bf,cf=fragments(a,b,acc);expected=acc.copy()
                        # Dense coordinates and FP64 exact multiply/add then FP32 rounding;
                        # independent of the transformer's shuffle/fragment code.
                        for s in range(stages):
                            for k in range(16):expected=(a[:,s,:,k,None].astype(np.float64)*b[:,s,k,None,:].astype(np.float64)+expected).astype('<f4')
                        _,_,ef=fragments(a,b,expected)
                        first=len(d.allocations)
                        try:
                            data=[af.tobytes(),bf.tobytes(),cf.tobytes(),np.full((W*32+2,4),991,dtype='<f4').tobytes()]
                            params=[d.allocate(x) for x in data];d.launch(fn,params,(grid,1,1),block=block);d.call('cuCtxSynchronize')
                            for i in range(3):assert d.read_checked(params[i])==data[i]
                            got=np.frombuffer(d.read_checked(params[3]),'<f4').reshape(-1,4)
                            assert np.all(got[-2:]==991)
                            assert got[:-2].tobytes()==ef.tobytes(),(stages,alias,block,grid,family,float(np.max(np.abs(got[:-2].reshape(ef.shape)-ef))))
                            report['checks'].append({'stages':stages,'alias':alias,'block':block,'grid':grid,'warps':W,'family':family,'cpu_exact':True,'guards_and_inputs':True})
                        finally:
                            while len(d.allocations)>first:
                                ptr,_,_=d.allocations.pop();d.call('cuMemFree_v2',ptr)
        report['passed']=True
    except BaseException as exc:report['error']=repr(exc);raise
    finally:
        if d:d.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'cases':len(report['checks'])}))


if __name__=='__main__':main()
