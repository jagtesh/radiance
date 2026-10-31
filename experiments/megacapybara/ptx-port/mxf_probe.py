#!/usr/bin/env python3
"""Execute explicit block-scaled MMA lowering against independent dense arithmetic."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from driver_probe import Driver
from tf32_probe import kernel
from lower_tf32 import PATTERN as TF_PATTERN
from lower_mxf import lower, PREFIX, TYPES


def values(raw,kind):
    e,m,bias=TYPES[kind]
    v=raw.astype(np.uint32)&((1<<(1+e+m))-1)
    exp=(v>>m)&((1<<e)-1);mant=v&((1<<m)-1)
    out=np.where(exp==0,mant*2.**(1-bias-m),(1+mant/2.**m)*2.**(exp.astype(np.int32)-bias))
    out=np.where(v>>(e+m),-out,out)
    if kind=='e4m3':out=np.where((v&127)==127,np.nan,out)
    return out.astype('<f4')


def packed(a,b,atype):
    if atype=='e2m1':a=a<<2
    W=a.shape[0];af=np.zeros((W,32,4),'<u4');bf=np.zeros((W,32,2),'<u4')
    for lane in range(32):
        g,t=divmod(lane,4)
        for i in range(16):af[:,lane,i//4] |= a[:,g+(8 if (i//4)%2 else 0),t*4+i%4+(16 if i>=8 else 0)].astype('<u4') << ((i%4)*8)
        for i in range(8):bf[:,lane,i//4] |= b[:,t*4+i%4+(16 if i>=4 else 0),g].astype('<u4') << ((i%4)*8)
    return af,bf


def fragment_c(acc):
    return np.stack([np.stack([acc[:,g,2*t],acc[:,g,2*t+1],acc[:,g+8,2*t],acc[:,g+8,2*t+1]],axis=-1) for g in range(8) for t in range(4)],axis=1)


def source(at,ba,ta,bs,tb,lowerer=lower):
    s=kernel(1,True).replace('.param .u64 D){','.param .u64 D,.param .u64 SA,.param .u64 SB){')
    s=s.replace('ld.param.u64 %ap,[A];','.reg .b64 %sap,%sbp,%soff; .reg .b32 %sfa,%sfb;\nld.param.u64 %sap,[SA]; ld.param.u64 %sbp,[SB]; mul.wide.u32 %soff,%idx,4;\nld.param.u64 %ap,[A];')
    # idx is only defined after thread/block arithmetic; load scales immediately before MMA.
    s=s.replace('mul.wide.u32 %soff,%idx,4;','')
    ins=PREFIX+at+'.e4m3.f32.ue8m0 {%c0,%c1,%c2,%c3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3}, %sfa, {'+f'{ba}, {ta}'+'}, %sfb, {'+f'{bs}, {tb}'+'};'
    ins='mul.wide.u32 %soff,%idx,4; add.u64 %sap,%sap,%soff; add.u64 %sbp,%sbp,%soff; ld.global.u32 %sfa,[%sap]; ld.global.u32 %sfb,[%sbp];\n'+ins
    return lowerer(TF_PATTERN.sub(lambda _:ins,s))[0]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();args.out.mkdir(exist_ok=False,parents=True)
    report=dict(passed=False,checks=[],scope='Changed PTX, finite operands and moderate scales; serial FP32 oracle, no native NVIDIA MMA rounding comparison',sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('lower_mxf.py'))})
    d=None
    try:
        d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so'));report['device']=d.name;rng=np.random.default_rng(3173)
        selectors=[(v,t,v,t) for t in range(2) for v in range(4)]+[(0,1,3,2),(3,0,1,3)]
        for at in TYPES:
            for ba,ta,bs,tb in selectors:
                text=source(at,ba,ta,bs,tb);(args.out/f'{at}-{ba}-{ta}-{bs}-{tb}.ptx').write_text(text);fn,_=d.module(text.encode(),'tf32_test')
                for W in (1,8):
                    e,m,_=TYPES[at];a=rng.integers(0,1<<(e+m+1),(W,16,32),dtype='<u4');b=rng.integers(0,256,(W,32,8),dtype='<u4')
                    if at=='e4m3':a[(a&127)==127]=0
                    b[(b&127)==127]=0
                    # Different values in every scale lane/byte catch selector mistakes.
                    sa=rng.integers(123,132,(W,32,4),dtype=np.uint8);sb=rng.integers(123,132,(W,32,4),dtype=np.uint8)
                    ad=values(a,at);bd=values(b,'e4m3');acc=rng.normal(size=(W,16,8)).astype('<f4');expected=acc.copy()
                    for row in range(16):
                        g=row%8;h=row//8;asc=2.**(sa[:,g*4+2*ta+h,ba].astype(np.int32)-127)
                        ad[:,row,:]=(ad[:,row,:]*asc[:,None]).astype('<f4')
                    for col in range(8):
                        bsc=2.**(sb[:,col*4+tb,bs].astype(np.int32)-127);bd[:,:,col]=(bd[:,:,col]*bsc[:,None]).astype('<f4')
                    for k in range(32):expected=(ad[:,:,k,None].astype(np.float64)*bd[:,k,None,:].astype(np.float64)+expected).astype('<f4')
                    af,bf=packed(a,b,at);cf=fragment_c(acc);ef=fragment_c(expected)
                    data=[af.tobytes(),bf.tobytes(),cf.tobytes(),np.full((W*32+2,4),991,dtype='<f4').tobytes(),sa.tobytes(),sb.tobytes()];first=len(d.allocations)
                    try:
                        ptrs=[d.allocate(v) for v in data];d.launch(fn,ptrs,(1,1,1),block=W*32);d.call('cuCtxSynchronize')
                        for i in (0,1,2,4,5):assert d.read_checked(ptrs[i])==data[i]
                        got=np.frombuffer(d.read_checked(ptrs[3]),'<f4').reshape(-1,4);assert np.all(got[-2:]==991)
                        assert got[:-2].tobytes()==ef.tobytes(),(at,ba,ta,bs,tb,W,float(np.max(abs(got[:-2].reshape(ef.shape)-ef))))
                        report['checks'].append(dict(atype=at,selectors=[ba,ta,bs,tb],warps=W,cpu_exact=True,guards_and_inputs=True))
                    finally:
                        while len(d.allocations)>first:
                            ptr,_,_=d.allocations.pop();d.call('cuMemFree_v2',ptr)
        report['passed']=True
    except BaseException as exc:report['error']=repr(exc);raise
    finally:
        if d:d.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,cases=len(report['checks']))))


if __name__=='__main__':main()
