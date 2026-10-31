#!/usr/bin/env python3
"""Complete recovered DFlash TC attention against dense CPU attention.

Contract from original PTX addressing: Q[sequence,8,32,128], cached KV
[slot,8,2048,128] half, current KV[sequence,8,8,128] half, DraftTable[6,15].
All eight current draft positions are visible; cached history uses a 2048-row
ring and excludes g_ctx_gap most recent rows. Partial output is
[sequence,33,8 KV-heads,8 positions,4 query-heads,130]: natural max,
denominator,128 weighted values (last two query axes flattened in storage).
Native grid=(33,8,sequences),128 threads,43520 shared bytes. No GPU work
has been validated merely by preparing this test.
"""
import argparse,ctypes as c,hashlib,json,re
from pathlib import Path
import numpy as np
from driver_probe import Driver
from migrate_ptx import module_text,entry_spans,isolate_module
from lower_ldmatrix import lower


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--module',type=int,choices=(9,10,16),default=16);ap.add_argument('--full-module',action='store_true');ap.add_argument('--scalar',action='store_true',help='Compare the original non-TC attention path');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,checks=[],scope=__doc__,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('lower_ldmatrix.py'))});d=None
    try:
        original=module_text(Path(__file__).parents[1]/'recovered-full-v1.38',f'full-{args.module:03d}.ptx.xz');spans=entry_spans(original)
        symbol=next(n for n,_,_ in spans if ('19attn_partial_kernel' if args.scalar else '22attn_partial_tc_kernel') in n)
        changed,count=lower(original if args.full_module else isolate_module(original,symbol,spans));assert count==(64 if args.full_module or not args.scalar else 0)
        (args.out/'module.ptx').write_text(changed)
        d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so'));report['device']=d.name;report['path']='scalar' if args.scalar else 'TC'
        fn,_=d.module(changed.encode(),symbol)
        globalsymbol=re.search(r'^\.global[^\n]*\s(\S*g_ctx_gapE);',original,re.M)[1]
        getglobal=d.lib.cuModuleGetGlobal_v2;getglobal.argtypes=[c.POINTER(c.c_uint64),c.POINTER(c.c_size_t),c.c_void_p,c.c_char_p];getglobal.restype=c.c_int
        address=c.c_uint64();size=c.c_size_t();assert getglobal(c.byref(address),c.byref(size),d.modules[-1],globalsymbol.encode())==0 and size.value==4
        rng=np.random.default_rng(310116)
        for sequences,pos,gap in ((1,0,0),(1,3,0),(1,65,3),(2,2049,0)):
            for family in ('zero_q','random'):
                q=rng.normal(0,.3,(sequences,8,32,128)).astype('<f4')
                if family=='zero_q':q[:]=0
                history_k=rng.normal(0,.3,(2,8,2048,128)).astype('<f2')
                history_v=(rng.integers(-16,17,(2,8,2048,128))/16).astype('<f2')
                current_k=rng.normal(0,.3,(sequences,8,8,128)).astype('<f2')
                current_v=(rng.integers(-16,17,(sequences,8,8,128))/16).astype('<f2')
                table=np.zeros((6,15),dtype='<i4');table[1,:sequences]=pos;table[2,:sequences]=np.arange(sequences)[::-1]
                initial=np.full((sequences,33,8,32,130),-991,dtype='<f4')
                data=[q.tobytes(),history_k.tobytes(),history_v.tobytes(),current_k.tobytes(),current_v.tobytes(),table.tobytes(),initial.tobytes()]
                first=len(d.allocations)
                try:
                    pointers=[d.allocate(v) for v in data];hostgap=c.c_int(gap);d.call('cuMemcpyHtoD_v2',address,c.byref(hostgap),4)
                    params=(c.c_void_p*7)(*(c.addressof(p) for p in pointers))
                    d.call('cuLaunchKernel',fn,33,8,sequences,256 if args.scalar else 128,1,1,59904 if args.scalar else 43520,None,params,None);d.call('cuCtxSynchronize')
                    for i in range(6):assert d.read_checked(pointers[i])==data[i]
                    partial=np.frombuffer(d.read_checked(pointers[6]),'<f4').reshape(initial.shape)
                    weights=np.exp(partial[...,0].astype(np.float64)-partial[...,0].max(axis=1)[:,None])
                    grouped=(partial[...,2:]*weights[...,None]).sum(axis=1)/(partial[...,1]*weights).sum(axis=1)[...,None]
                    actual=grouped.reshape(sequences,8,8,4,128).transpose(0,2,1,3,4).reshape(sequences,8,32,128)
                    expected=np.empty_like(actual);length=max(min(pos,2048)-gap,0);ring=(np.arange(length)+max(pos,2048))%2048
                    for seq in range(sequences):
                        slot=table[2,seq]
                        for h in range(32):
                            k=np.concatenate((history_k[slot,h//4,ring],current_k[seq,:,h//4]),axis=0).astype(np.float64)
                            v=np.concatenate((history_v[slot,h//4,ring],current_v[seq,:,h//4]),axis=0).astype(np.float64)
                            qref=q[seq,:,h] if args.scalar else q[seq,:,h].astype('<f2')
                            scores=qref.astype(np.float64)@k.T/np.sqrt(128)
                            probs=np.exp(scores-scores.max(axis=1)[:,None]);probs/=probs.sum(axis=1)[:,None]
                            expected[seq,:,h]=probs@v
                    assert np.isfinite(actual).all()
                    error=float(np.max(np.abs(actual-expected)));report['last_error']=error
                    assert error<.003,(sequences,pos,gap,family,error)
                    report['checks'].append(dict(sequences=sequences,pos=pos,gap=gap,family=family,max_absolute_error=error,guards_and_inputs=True))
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
