#!/usr/bin/env python3
"""Validation harness only. All timed arithmetic is compiled HIP/PTX graph replay.

Synthetic packing references plus genuine unchanged checkpoint groups, guarded
allocations, same-stream capture and comparison with the existing PTX fallback.
"""
import argparse, ctypes as c, hashlib, json, re
from pathlib import Path
import numpy as np
from driver_probe import Driver
from gemv_lowered_probe import varying_quant_weights
from fp6_checkpoint_probe import unpack
from match_gemv_weights import metadata
from migrate_ptx import module_text, entry_spans, isolate_module
from lower_mxf import lower
from lower_fp6_gemv import reconstruct
from check_gemv_dump import fp8, unpack as unpack_target

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--library',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--checkpoint',type=Path)
    ap.add_argument('--target',type=Path)
    ap.add_argument('--full-activation-codes',action='store_true')
    ap.add_argument('--fp8-matrix',action='store_true')
    ap.add_argument('--dot4-small',action='store_true')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'run-probe.py').write_bytes(Path(__file__).read_bytes())
    report=dict(passed=False,checks=[],timings=[],library_sha256=hashlib.sha256(a.library.read_bytes()).hexdigest(),probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},scope=__doc__)
    d=None
    try:
        d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so'))
        report['device']=d.name
        lib=c.CDLL(str(a.library));run=lib.mc_native_gemv
        run.argtypes=[c.c_int,c.c_int,c.POINTER(c.c_void_p),c.c_void_p];run.restype=c.c_int
        text=module_text(Path(__file__).parents[1]/'recovered-full-v1.38','full-015.ptx.xz');spans=entry_spans(text)
        rng=np.random.default_rng(812731)
        def check(fmt,M,N,K,split,weights,scales,dense,label,benchmark=False):
            sx=rng.integers(125,130,(M,K//32),dtype=np.uint8)
            choices=rng.integers(0,4,(M,K))
            x=np.array([0,0x38,0x40,0xb8],np.uint8)[choices]
            if a.full_activation_codes:
                x=rng.integers(0,256,(M,K),dtype=np.uint8)
                x[(x&127)==127]=0 # NaN is outside the finite-operand contract.
            if label=='subnormal':
                x=rng.integers(1,8,(M,K),dtype=np.uint8) | (rng.integers(0,2,(M,K),dtype=np.uint8)*128)
            decoded=fp8(x)*np.repeat(2.**(sx.astype(np.int32)-127),32,axis=1)
            expected=decoded.astype(np.float64)@dense.astype(np.float64).T
            first=len(d.allocations)
            data=[weights,scales,x.tobytes(),sx.tobytes(),np.zeros(M*N+2,'<f4').tobytes()]
            try:
                p=[d.allocate(v) for v in data];params=p+[c.c_int(v) for v in (M,N,K,split,int(split<K),0)]
                arg=(c.c_void_p*11)(*(c.addressof(v) for v in params))
                def launch(stream=None,strict=None):
                    if split<K:d.call('cuMemcpyHtoD_v2',p[4],c.create_string_buffer(data[4]),len(data[4]))
                    rc=run(fmt,(3 if a.dot4_small else 2 if a.fp8_matrix else 0) if strict is None else strict,arg,stream)
                    assert rc==0,('native launch',rc)
                launch();d.call('cuCtxSynchronize')
                got=np.frombuffer(d.read_checked(p[4]),'<f4');assert np.all(got[-2:]==0)
                for i in range(4):assert d.read_checked(p[i])==data[i]
                actual=got[:-2].reshape(M,N)
                abs_error=float(np.max(np.abs(actual-expected)))
                # Forward dot bound normalized by sum(abs(products)), robust to
                # cancellation. Record absolute error as well as this ratio.
                bound=np.abs(decoded.astype(np.float64))@np.abs(dense.astype(np.float64)).T
                norm=float(np.max(np.abs(actual-expected)/np.maximum(bound,1e-30)))
                assert np.all(np.isfinite(actual)) and norm<=2e-6,(fmt,M,K,label,abs_error,norm)
                row=dict(format=fmt,M=M,N=N,K=K,split=split,label=label,max_absolute_error=abs_error,max_error_over_abs_dot=norm,inputs_and_guards=True)
                if fmt in (2,3) and K<=512 and not a.full_activation_codes:
                    launch(strict=1);d.call('cuCtxSynchronize')
                    strict=np.frombuffer(d.read_checked(p[4]),'<f4')[:-2].reshape(M,N)
                    assert strict.tobytes()==expected.astype('<f4').tobytes()
                    row['scalar_hip_exact']=True
                if benchmark:
                    symbol=next(n for n,_,_ in spans if f'14mx_gemv_kernelILNS0_8MxFormatE{fmt}ELi1EE' in n)
                    original=isolate_module(text,symbol,spans)
                    source=reconstruct(original,symbol) if fmt in (2,3) else lower(original)[0]
                    (a.out/f'baseline-f{fmt}-m{M}-{label}.ptx').write_text(source)
                    fn,_=d.module(source.encode(),symbol)
                    d.launch(fn,params,((N+127)//128,1,1));d.call('cuCtxSynchronize')
                    old=np.frombuffer(d.read_checked(p[4]),'<f4')[:-2].reshape(M,N)
                    diff=float(np.max(np.abs(actual-old)))
                    assert np.all(np.isfinite(old)) and np.max(np.abs(old-expected)/np.maximum(bound,1e-30))<=2e-6
                    timing=dict(format=fmt,M=M,N=N,K=K,label=label,max_difference_from_ptx=diff)
                    timing['native']=d.benchmark(lambda stream:launch(stream),nodes=4,repeats=1,batches=5)
                    timing['translated_scalar']=d.benchmark(lambda stream:d.launch(fn,params,((N+127)//128,1,1),stream=stream),nodes=4,repeats=1,batches=5)
                    timing['speedup']=timing['translated_scalar']['median_us']/timing['native']['median_us']
                    report['timings'].append(timing)
                report['checks'].append(row)
            finally:
                while len(d.allocations)>first:
                    ptr,_,_=d.allocations.pop();d.call('cuMemFree_v2',ptr)
        for fmt in (1,2,3,4):
            for M in (1,2,8,16):
                for N,K,split in ((128,256,256),(256,512,512),(128,512,256)):
                    w,s,dense=varying_quant_weights(N,K,rng,fmt)
                    check(fmt,M,N,K,split,w,s,dense,'synthetic',benchmark=M in (1,16) and K==256)
            for M in (1,16):
                w,s,dense=varying_quant_weights(128,256,rng,fmt)
                check(fmt,M,128,256,256,w,s,dense,'subnormal')
        if a.checkpoint:
            meta,hh,mh=metadata(a.checkpoint);w=next(b for b in meta['blobs'] if b['name']=='fc.w');s=next(b for b in meta['blobs'] if b['name']=='fc.s')
            assert w['format']=='e2m3' and w['cols']==25600
            report['checkpoint']=dict(path=str(a.checkpoint),header_sha256=hh,metadata_sha256=mh)
            for start in (0,w['rows']-128):
                K=w['cols']
                with a.checkpoint.open('rb') as f:
                    f.seek(w['offset']+start*K*3//4);wb=f.read(128*K*3//4)
                    f.seek(s['offset']+start*K//32);sb=f.read(128*K//32)
                dense=unpack(wb,sb,128,K)
                for M in (1,8,16):check(2,M,128,K,K,wb,sb,dense,f'fc-row{start}',benchmark=True)
        if a.target:
            meta,hh,mh=metadata(a.target);report['target']=dict(path=str(a.target),header_sha256=hh,metadata_sha256=mh)
            for fmt,kind in ((1,'e2m1'),(4,'e4m3')):
                w=next(b for b in meta['blobs'] if b.get('kind')=='mx_weights' and b.get('format')==kind and b.get('rows',0)>=16 and b.get('cols',0)%256==0)
                s=next(b for b in meta['blobs'] if b['name']==w['name'][:-1]+'s');K=w['cols'];N=min(128,w['rows'])
                for start in sorted({0,w['rows']-N}):
                    with a.target.open('rb') as f:
                        wbsize=N*K//(2 if fmt==1 else 1)
                        f.seek(w['offset']+start*K//(2 if fmt==1 else 1));wb=f.read(wbsize)
                        f.seek(s['offset']+start*K//32);sb=f.read(N*K//32)
                    wg=16*K//(2 if fmt==1 else 1);sg=16*K//32
                    dense=np.concatenate([unpack_target(wb[g*wg:(g+1)*wg],sb[g*sg:(g+1)*sg],K,fmt) for g in range(N//16)])
                    for M in (1,8,16):check(fmt,M,N,K,K,wb,sb,dense,f'target-f{fmt}-row{start}',benchmark=True)
        report['passed']=True
    except BaseException as exc:report['error']=repr(exc);raise
    finally:
        if d:d.close()
        (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,cases=len(report['checks']),timings=[dict(format=t['format'],M=t['M'],K=t['K'],speedup=t['speedup']) for t in report['timings']])))
if __name__=='__main__':main()
