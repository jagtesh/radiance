#!/usr/bin/env python3
"""Bounded complete recovered FP16-KV attention verification against dense CPU attention.

ABI recovered from native launch_verify<0,0> and original device addressing:
grid=(splits,4,batch*ceil(rows*6/64)),128 threads,65536 shared bytes;
Q[token,24,256], KV[head,capacity,256], output[token,24,split,260].
Each output stores max-log2, denominator, two padding floats, weighted values.
This fixture covers one sequence, linear causality and binary-tree ancestor masks.
"""
import argparse,ctypes as c,hashlib,json,sys
sys.path.insert(0,str(__import__("pathlib").Path(__file__).parents[1]/"ptx-port"))
from pathlib import Path
import numpy as np
from driver_probe import Driver
from lower_ldmatrix import lower
from lower_f16 import lower as lower_f16
from compact_attn_shared import compact
from migrate_ptx import module_text,entry_spans,isolate_module


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--lower-f16',action='store_true');ap.add_argument('--splits',type=int,choices=(1,2,3),default=1);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,checks=[],scope=__doc__,sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).parents[1]/'ptx-port/lower_ldmatrix.py')})
    d=None
    try:
        source=module_text(Path(__file__).parents[1]/'recovered-full-v1.38','full-018.ptx.xz');spans=entry_spans(source)
        symbol=next(n for n,_,_ in spans if '18attn_verify_kernelILi0ELi0EE' in n)
        _,start,end=next(t for t in spans if t[0]==symbol)
        compacted,counts=compact(source[start:end]);report['shared_compaction']=counts
        isolated=isolate_module(source,symbol,spans).replace(source[start:end],compacted)
        changed,count=lower(isolated);assert count==64
        if args.lower_f16:
            changed,mma_count=lower_f16(changed);assert mma_count==128
            report['f16_mma_lowered']=mma_count
        (args.out/'entry.ptx').write_text(changed)
        d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so'));report['device']=d.name
        signatures={'cuLibraryLoadData':[c.POINTER(c.c_void_p),c.c_void_p,c.c_void_p,c.c_void_p,c.c_uint,c.c_void_p,c.c_void_p,c.c_uint],
            'cuLibraryGetKernel':[c.POINTER(c.c_void_p),c.c_void_p,c.c_char_p],'cuKernelGetFunction':[c.POINTER(c.c_void_p),c.c_void_p],
            'cuLaunchKernelEx':[c.c_void_p,c.c_void_p,c.POINTER(c.c_void_p),c.c_void_p]}
        for n,s in signatures.items():
            f=getattr(d.lib,n);f.argtypes=s;f.restype=c.c_int;d.api[n]=f
        data=c.create_string_buffer(Path('/tmp/mc-unchanged-translators/fatbins/fatbin-18.bin').read_bytes())
        library=c.c_void_p();option=c.c_int(1)
        d.call('cuLibraryLoadData',c.byref(library),data,None,None,0,c.byref(option),None,1)
        kernel=c.c_void_p();fn=c.c_void_p();d.call('cuLibraryGetKernel',c.byref(kernel),library,symbol.encode());d.call('cuKernelGetFunction',c.byref(fn),kernel)
        stream=c.c_void_p();d.call('cuStreamCreate',c.byref(stream),1)
        class Config(c.Structure):
            _fields_=[(n,c.c_uint) for n in ('gx','gy','gz','bx','by','bz','shared')]+[('stream',c.c_void_p),('attrs',c.c_void_p),('nattrs',c.c_uint)]

        attr=d.lib.cuKernelSetAttribute;attr.argtypes=[c.c_int,c.c_int,c.c_void_p,c.c_int];attr.restype=c.c_int
        rc=attr(8,67584,kernel,0);report['shared_attribute_rc']=rc
        report['attribute_api']='Original CUkernel setter, selected canonical CUfunction fallback only after real INVALID_VALUE'
        if rc:raise RuntimeError(f'cuFuncSetAttribute {rc}')
        rng=np.random.default_rng(310118)
        for rows,prefix in ((1,0),(8,0),(16,9),(16,64)):
            capacity=prefix+rows+32
            for family in ('zero_q','random','forest'):
                q=rng.normal(0,.3,(rows,24,256)).astype('<f4')
                if family=='zero_q':q[:]=0
                k=rng.normal(0,.3,(4,capacity,256)).astype('<f2')
                v=rng.integers(-16,17,(4,capacity,256)).astype('<f2')/16
                metadata=np.zeros(1024,dtype='<i4');metadata[0]=prefix
                ancestors=[]
                for t in range(rows):
                    ancestors.append((1<<t) | (ancestors[(t-1)//2] if t else 0))
                if family=='forest':
                    metadata[60]=1;metadata[301:301+rows]=ancestors
                initial=np.full((rows,24,args.splits,260),-991,dtype='<f4')
                data=[q.tobytes(),k.tobytes(),bytes(16),v.tobytes(),bytes(16),metadata.tobytes(),initial.tobytes()]
                first=len(d.allocations)
                try:
                    p=[d.allocate(x) for x in data]
                    params=p[:6]+[c.c_int(rows),c.c_int(capacity),c.c_int(args.splits),p[6],c.c_int((rows*6+63)//64),c.c_uint64(4*capacity if family=='forest' else 0)]
                    argv=(c.c_void_p*len(params))(*(c.addressof(x) for x in params))
                    if family=='random':
                        cfg=Config(args.splits,4,(rows*6+63)//64,128,1,1,67584,stream,None,0)
                        d.call('cuLaunchKernelEx',c.byref(cfg),fn,argv,None)
                    else:d.call('cuLaunchKernel',fn,args.splits,4,(rows*6+63)//64,128,1,1,67584,stream,argv,None)
                    d.call('cuCtxSynchronize')
                    for i in range(6):assert d.read_checked(p[i])==data[i]
                    result=np.frombuffer(d.read_checked(p[6]),'<f4').reshape(rows,24,args.splits,260)
                    factors=np.exp2(result[:,:,:,0].astype(np.float64)-result[:,:,:,0].max(axis=2)[:,:,None])
                    actual=(result[:,:,:,4:]*factors[:,:,:,None]).sum(axis=2)/(result[:,:,:,1]*factors).sum(axis=2)[:,:,None];expected=np.empty_like(actual)
                    for t in range(rows):
                        for h in range(24):
                            end=prefix+t+1
                            indices=np.arange(end)
                            if family=='forest':indices=indices[(indices<prefix) | np.array([bool(ancestors[t] & (1<<int(max(0,i-prefix)))) for i in indices])]
                            scores=q[t,h].astype(np.float64)@k[h//6,indices].astype(np.float64).T/16
                            probs=np.exp(scores-scores.max());probs/=probs.sum()
                            expected[t,h]=probs@v[h//6,indices].astype(np.float64)
                    report['last_output_summary']=dict(first=result[0,0,0,:12].tolist(),nonfinite=int(np.count_nonzero(~np.isfinite(actual))))
                    (args.out/'last-output.bin').write_bytes(result.tobytes())
                    assert np.isfinite(actual).all()
                    error=float(np.max(np.abs(actual-expected)))
                    assert error<.003,(rows,prefix,family,error,actual[0,0,:4].tolist(),expected[0,0,:4].tolist())
                    assert np.all(result[:,:,:,2:4]==-991)
                    report['checks'].append(dict(rows=rows,prefix=prefix,family=family,splits=args.splits,max_absolute_error=error,guards_and_inputs=True))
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
