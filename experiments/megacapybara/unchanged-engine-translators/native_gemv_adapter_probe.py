#!/usr/bin/env python3
"""Whole-library native HIP adapter checks, including CUDA stream capture.

Python supplies fixtures only; actual launches cross the engine's LD_AUDIT hook.
"""
import argparse,ctypes as c,json,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/'ptx-port'))
import numpy as np
from driver_probe import Driver
from gemv_lowered_probe import varying_quant_weights
from check_gemv_dump import fp8
from migrate_ptx import module_text,entry_spans

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,checks=[],scope=__doc__,policy=os.getenv('MC_NATIVE_GEMV_POLICY','fp16'));d=None
    try:
        d=Driver(Path(os.environ['MC_REAL_CUDA_LIB']))
        for name,sig in {
            'cuLibraryLoadData':[c.POINTER(c.c_void_p),c.c_void_p,c.c_void_p,c.c_void_p,c.c_uint,c.c_void_p,c.c_void_p,c.c_uint],
            'cuLibraryGetKernel':[c.POINTER(c.c_void_p),c.c_void_p,c.c_char_p],
            'cuKernelGetFunction':[c.POINTER(c.c_void_p),c.c_void_p],
            'cuLaunchKernelEx':[c.c_void_p,c.c_void_p,c.POINTER(c.c_void_p),c.c_void_p],
        }.items():
            fn=getattr(d.lib,name);fn.argtypes=sig;fn.restype=c.c_int;d.api[name]=fn
        class Config(c.Structure):
            _fields_=[(n,c.c_uint) for n in ('gx','gy','gz','bx','by','bz','shared')]+[('stream',c.c_void_p),('attrs',c.c_void_p),('nattrs',c.c_uint)]
        image=c.create_string_buffer(Path('/tmp/mc-unchanged-translators/fatbins/fatbin-15.bin').read_bytes())
        library=c.c_void_p();preserved=c.c_int(1) # CU_LIBRARY_BINARY_IS_PRESERVED, as used by the engine
        d.call('cuLibraryLoadData',c.byref(library),image,None,None,0,c.byref(preserved),None,1)
        text=module_text(Path(__file__).parents[1]/'recovered-full-v1.38','full-015.ptx.xz');spans=entry_spans(text)
        rng=np.random.default_rng(98135);stream=c.c_void_p();d.call('cuStreamCreate',c.byref(stream),1)
        for fmt in (1,2,3,4):
            for M in (1,2,8,16):
                N=144;K=512;split=256 # partial CTA tail + two original atomic splits
                w,s,dense=varying_quant_weights(N,K,rng,fmt)
                x=rng.integers(0,256,(M,K),np.uint8);x[(x&127)==127]=0
                xs=rng.integers(125,130,(M,K//32),np.uint8)
                decoded=fp8(x)*np.repeat(2.**(xs.astype(np.int32)-127),32,axis=1)
                expected=decoded.astype(np.float64)@dense.astype(np.float64).T
                bound=np.abs(decoded.astype(np.float64))@np.abs(dense.astype(np.float64)).T
                y=np.zeros(M*N+2,'<f4');y[-2:]=991
                data=[w,s,x.tobytes(),xs.tobytes(),y.tobytes()];first=len(d.allocations)
                p=[d.allocate(v) for v in data];params=p+[c.c_int(v) for v in (M,N,K,split,1,0)]
                arg=(c.c_void_p*11)(*(c.addressof(v) for v in params))
                symbol=next(n for n,_,_ in spans if f'14mx_gemv_kernelILNS0_8MxFormatE{fmt}ELi{2 if M>8 else 1}EE' in n)
                kernel=c.c_void_p();fn=c.c_void_p()
                d.call('cuLibraryGetKernel',c.byref(kernel),library,symbol.encode());d.call('cuKernelGetFunction',c.byref(fn),kernel)
                cfg=Config(4,1,1,256,1,1,0,stream,None,0)
                for route in ('default','legacy','per-thread','ordinary','extended','graph'):
                    d.call('cuMemcpyHtoD_v2',p[4],c.create_string_buffer(data[4]),len(data[4]))
                    def launch():d.call('cuLaunchKernel',fn,4,1,1,256,1,1,0,stream,arg,None)
                    if route=='default':d.call('cuLaunchKernel',fn,4,1,1,256,1,1,0,None,arg,None)
                    elif route in ('legacy','per-thread'):d.call('cuLaunchKernel',fn,4,1,1,256,1,1,0,c.c_void_p(1 if route=='legacy' else 2),arg,None)
                    elif route=='ordinary':launch()
                    elif route=='extended':d.call('cuLaunchKernelEx',c.byref(cfg),fn,arg,None)
                    else:
                        graph=c.c_void_p();exe=c.c_void_p()
                        d.call('cuStreamBeginCapture_v2',stream,0);launch();d.call('cuStreamEndCapture',stream,c.byref(graph))
                        d.call('cuGraphInstantiateWithFlags',c.byref(exe),graph,0);d.call('cuGraphLaunch',exe,stream)
                        d.call('cuCtxSynchronize');d.call('cuGraphExecDestroy',exe);d.call('cuGraphDestroy',graph)
                    d.call('cuCtxSynchronize');got=np.frombuffer(d.read_checked(p[4]),'<f4');assert np.all(got[-2:]==991)
                    for i in range(4):assert d.read_checked(p[i])==data[i]
                    error=float(np.max(np.abs(got[:-2].reshape(M,N)-expected)/np.maximum(bound,1e-30)))
                    assert error<=2e-6,(fmt,M,route,error)
                    report['checks'].append(dict(fmt=fmt,M=M,N=N,K=K,split=split,route=route,max_error_over_abs_dot=error,guards_and_inputs=True))
                # An unsupported parameter must be rejected before kernel submission.
                params[-1].value=1
                assert d.api['cuLaunchKernel'](fn,4,1,1,256,1,1,0,stream,arg,None)!=0
                params[-1].value=0
                while len(d.allocations)>first:
                    ptr,_,_=d.allocations.pop();d.call('cuMemFree_v2',ptr)
        d.call('cuStreamDestroy_v2',stream);report['passed']=True
    except BaseException as e:report['error']=repr(e);raise
    finally:
        if d:d.close()
        (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,cases=len(report['checks']))))
if __name__=='__main__':main()
