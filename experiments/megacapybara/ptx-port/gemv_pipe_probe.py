#!/usr/bin/env python3
"""Whole recovered PIPE GEMV: numerical tests, never a serving benchmark.

This exercises the real packing/unpacking, shared staging, loop, split-K,
output layout and lowered arithmetic. It does not validate arbitrary weight
layouts or end-to-end engine quality.
"""
import argparse, ctypes as c, hashlib, json, re
from pathlib import Path
import numpy as np
from driver_probe import Driver
from lower_mxf import lower
from migrate_ptx import module_text, entry_spans, isolate_module


def varying_quant_weights(N,K,rng,fmt):
    codes=rng.integers(0,16,(N,K),dtype=np.uint8)
    rows,cols=np.indices((N,K));lane=(rows%8)*4+(cols%16)//4
    half=(rows%16)//8
    if fmt==1:
        tile=(rows//16)*(K//64)+cols//64;word=(cols%64)//16
        nibble=half*4+cols%4;offset=tile*512+lane*16+word*4+nibble//2
        packed=np.zeros(N*K//2,dtype=np.uint8)
        np.bitwise_or.at(packed,offset.ravel(),(codes<<((nibble%2)*4)).astype(np.uint8).ravel())
    else:
        # Native FP8 groups two MMA K=32 tiles in each lane's 32-byte load.
        tile=(rows//16)*(K//64)+cols//64;word=2*((cols%32)//16)+half
        offset=tile*1024+lane*32+(cols%64//32)*16+word*4+cols%4
        fp8=np.array([0,0x30,0x38,0x3c,0x40,0x44,0x48,0x4c,0x80,0xb0,0xb8,0xbc,0xc0,0xc4,0xc8,0xcc],dtype=np.uint8)
        packed=np.zeros(N*K,dtype=np.uint8);packed[offset.ravel()]=fp8[codes].ravel()
    scales=rng.integers(125,130,(N,K//32),dtype=np.uint8)
    sr,sk=np.indices(scales.shape);slane=(sr%8)*4+(sk%8)//4*2+(sr%16)//8
    soff=((sr//16)*(K//256)+sk//8)*128+slane*4+sk%4
    sdata=np.zeros(N*K//32,dtype=np.uint8);sdata[soff.ravel()]=scales.ravel()
    table=np.array([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],dtype='<f4')
    dense=table[codes]*np.repeat(2.**(scales.astype(np.int32)-127),32,axis=1)
    return packed.tobytes(),sdata.tobytes(),dense.astype('<f4')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,checks=[],scope=__doc__,sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('lower_mxf.py'))})
    d=None
    try:
        text=module_text(Path(__file__).parents[1]/'recovered-full-v1.38','full-015.ptx.xz');spans=entry_spans(text)
        d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so'));report['device']=d.name
        rng=np.random.default_rng(317541)
        for fmt in (1,):
            for group in (3,4):
                batch=8*group
                symbol=next(n for n,_,_ in spans if re.search(f'19mx_gemv_pipe_kernelILNS0_8MxFormatE{fmt}ELi{group}ELi1ELb0ELb0EE',n))
                lowered,count=lower(isolate_module(text,symbol,spans));(args.out/f'format-{fmt}-group-{group}.ptx').write_text(lowered);fn,_=d.module(lowered.encode(),symbol)
                # Match recovered host launch<format,group>:256 threads, ceil(N/128)*splits CTAs.
                shared={3:0xc940,4:0xdc40}[group]
                maximum=c.c_int();getattr(d.lib,'cuDeviceGetAttribute').argtypes=[c.POINTER(c.c_int),c.c_int,c.c_int]
                rc=d.lib.cuDeviceGetAttribute(c.byref(maximum),97,0)
                if rc or maximum.value<shared:
                    report.setdefault('skipped',[]).append(dict(format=fmt,group=group,required_shared=shared,max_optin_shared=maximum.value,query_rc=rc));continue
                attr=getattr(d.lib,'cuFuncSetAttribute');attr.argtypes=[c.c_void_p,c.c_int,c.c_int];attr.restype=c.c_int
                rc=attr(fn,8,shared)
                if rc:raise RuntimeError(f'cuFuncSetAttribute returned {rc}')
                for N,K,split in ((128,256,256),(256,512,512),(128,512,256)):
                    for weight in (0,1,-1,'varying'):
                        # All encoded cells equal; no assumption about row/block swizzling.
                        if weight=='varying':weights,wscale,dense=varying_quant_weights(N,K,rng,fmt)
                        else:
                            wcode={1:{0:0,1:0x22,-1:0xaa},4:{0:0,1:0x38,-1:0xb8}}[fmt][weight]
                            weights=bytes([wcode])*(N*K//(2 if fmt==1 else 1))
                            wscale=bytes([127])*(N*K//32)
                        choices=np.array([0,0x38,0x40,0xb8],dtype=np.uint8);v=rng.integers(0,4,(batch,K));x=choices[v]
                        xscale=bytes([127])*(batch*K//32)
                        decoded=np.array([0,1,2,-1],dtype='<f4')[v]
                        if weight=='varying':expected=(decoded.astype(np.float64)@dense.astype(np.float64).T).astype('<f4')
                        else:expected=np.repeat((decoded.sum(axis=1)*weight)[:,None],N,axis=1)
                        data=[weights,wscale,x.tobytes(),xscale,np.zeros(batch*N+2,dtype='<f4').tobytes()];first=len(d.allocations)
                        try:
                            pointers=[d.allocate(v) for v in data];parameters=pointers+[c.c_int(v) for v in (batch,N,K,split,int(split<K),0)]
                            argv=(c.c_void_p*len(parameters))(*(c.addressof(p) for p in parameters))
                            d.call('cuLaunchKernel',fn,(N//128)*(K//split),1,1,256,1,1,shared,None,argv,None);d.call('cuCtxSynchronize')
                            for i in range(4):assert d.read_checked(pointers[i])==data[i]
                            got=np.frombuffer(d.read_checked(pointers[4]),'<f4');assert np.all(got[-2:]==0)
                            assert got[:-2].tobytes()==expected.tobytes(),(fmt,batch,N,K,split,weight,got[:8].tolist(),expected[0,0].item())
                            report['checks'].append(dict(format=fmt,batch=batch,group=group,shared=shared,N=N,K=K,split=split,weight=weight,cpu_exact=True,guards_and_inputs=True))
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
