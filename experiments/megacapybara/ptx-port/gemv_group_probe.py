#!/usr/bin/env python3
"""Run a complete captured/source 16-row group through the repaired AMD GEMV.

Finite operands only. Compare exact serial FP32 arithmetic, with all input and
allocation guards checked. Reading source weights does not prove VRAM integrity.
"""
import argparse, ctypes as c, hashlib, json
from pathlib import Path
import numpy as np
from check_gemv_dump import unpack,fp8,ue8,stats
from driver_probe import Driver
from migrate_ptx import entry_spans


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('weights','wscales','x','xscales','ptx','out'):ap.add_argument('--'+n,required=True,type=Path)
    ap.add_argument('--format',required=True,type=int,choices=(1,4));ap.add_argument('--k',required=True,type=int);args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);K=args.k;assert K>0 and K%256==0
    raw=[getattr(args,n).read_bytes() for n in ('weights','wscales','x','xscales')]
    assert len(raw[2])==K and len(raw[3])==K//32
    w=unpack(raw[0],raw[1],K,args.format);x=fp8(np.frombuffer(raw[2],np.uint8))*np.repeat(ue8(np.frombuffer(raw[3],np.uint8)),32)
    assert np.isfinite(w).all() and np.isfinite(x).all()
    expected=np.zeros(16,dtype='<f4')
    for start in range(0,K,256):
        block=np.zeros(16,dtype='<f4')
        for k in range(start,start+256):block=(w[:,k].astype(np.float64)*float(x[k])+block).astype('<f4')
        expected=(expected+block).astype('<f4')
    assert np.isfinite(expected).all()
    text=args.ptx.read_text();symbol=entry_spans(text)[0][0]
    assert f'14mx_gemv_kernelILNS0_8MxFormatE{args.format}ELi1EE' in symbol
    report=dict(passed=False,scope=__doc__,K=K,format=args.format,weights=stats(w),x=stats(x),
      sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.weights,args.wscales,args.x,args.xscales,args.ptx,Path(__file__),Path(__file__).with_name('check_gemv_dump.py'))})
    d=None
    try:
        d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so'));fn,_=d.module(text.encode(),symbol)
        raw.append(np.full(18,991,dtype='<f4').tobytes());ptrs=[d.allocate(v) for v in raw]
        params=ptrs+[c.c_int(v) for v in (1,16,K,K,0,0)];d.launch(fn,params,(1,1,1),block=256);d.call('cuCtxSynchronize')
        for i in range(4):assert d.read_checked(ptrs[i])==raw[i]
        got=np.frombuffer(d.read_checked(ptrs[4]),'<f4');assert np.all(got[-2:]==991)
        (args.out/'gpu.bin').write_bytes(got[:16].tobytes());(args.out/'cpu.bin').write_bytes(expected.tobytes())
        report['max_abs_error']=float(np.max(abs(got[:16]-expected)))
        assert got[:16].tobytes()==expected.tobytes(),report['max_abs_error']
        report.update(passed=True,cpu_exact=True,guards_and_inputs=True,device=d.name)
    except BaseException as exc:report['error']=repr(exc);raise
    finally:
        if d:d.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,K=K,cpu_exact=True)))


if __name__=='__main__':main()
