#!/usr/bin/env python3
"""Check one native 16-output-row quantized GEMV group on the CPU.

Use the exact first bad group's complete K span, not a weight-file prefix.
Output records arithmetic diagnostics; it does not certify engine parity.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np


def fp8(raw):
    v=np.asarray(raw,dtype=np.uint8);e=((v>>3)&15).astype(np.int32);m=(v&7).astype(np.float64)
    mag=np.where(e==0,m/512.,np.ldexp(1.+m/8.,e-7))
    return np.where((v&127)==127,np.nan,np.copysign(mag,np.where(v&128,-1.,1.))).astype('<f4')


def ue8(raw):
    v=np.asarray(raw,dtype=np.uint8)
    return np.where(v==255,np.nan,np.ldexp(np.ones(v.shape),v.astype(np.int32)-127)).astype('<f4')


def unpack(weights,scales,K,fmt):
    w=np.frombuffer(weights,dtype=np.uint8);s=np.frombuffer(scales,dtype=np.uint8)
    assert len(w)==16*K//(2 if fmt==1 else 1) and len(s)==16*K//32
    r,k=np.indices((16,K));lane=(r%8)*4+(k%16)//4;half=r//8
    if fmt==1:
        nibble=half*4+k%4;offset=(k//64)*512+lane*16+((k%64)//16)*4+nibble//2
        codes=(w[offset]>>((nibble%2)*4))&15
        magnitude=np.array([0,.5,1,1.5,2,3,4,6],dtype='<f4')[codes&7]
        dense=np.copysign(magnitude,np.where(codes&8,-1.,1.))
    else:
        offset=(k//64)*1024+lane*32+((k%64)//32)*16+(2*((k%32)//16)+half)*4+k%4
        dense=fp8(w[offset])
    sr,sk=np.indices((16,K//32));slane=(sr%8)*4+(sk%8)//4*2+sr//8
    soff=(sk//8)*128+slane*4+sk%4
    return dense*np.repeat(ue8(s[soff]),32,axis=1)


def stats(v):
    finite=np.isfinite(v);f=v[finite]
    return dict(elements=v.size,nonfinite=int((~finite).sum()),nan=int(np.isnan(v).sum()),
                minimum=float(f.min()) if f.size else None,maximum=float(f.max()) if f.size else None)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('weights','wscales','x','xscales','out'):ap.add_argument('--'+name,required=True,type=Path)
    ap.add_argument('--k',required=True,type=int);ap.add_argument('--format',required=True,type=int,choices=(1,4));args=ap.parse_args()
    assert args.k>0 and args.k%256==0
    files={n:getattr(args,n).read_bytes() for n in ('weights','wscales','x','xscales')}
    assert len(files['x'])==args.k and len(files['xscales'])==args.k//32
    w=unpack(files['weights'],files['wscales'],args.k,args.format)
    x=fp8(np.frombuffer(files['x'],np.uint8))*np.repeat(ue8(np.frombuffer(files['xscales'],np.uint8)),32)
    with np.errstate(invalid='ignore',over='ignore'):
        double=w.astype(np.float64)@x.astype(np.float64)
        # Recovered kernel accumulates eight K32 fragments into a K256 block,
        # then adds that block to the persistent accumulator.
        serial=np.zeros(16,dtype='<f4')
        for start in range(0,args.k,256):
            block=np.zeros(16,dtype='<f4')
            for k in range(start,start+256):block=(w[:,k].astype(np.float64)*float(x[k])+block).astype('<f4')
            serial=(serial+block).astype('<f4')
    report=dict(scope=__doc__,format=args.format,K=args.k,
                sha256={n:hashlib.sha256(v).hexdigest() for n,v in files.items()},
                decoded_weights=stats(w),decoded_x=stats(x),fp64_output=stats(double),serial_fp32_output=stats(serial),
                fp64_values=[float(v) if np.isfinite(v) else str(v) for v in double],
                serial_fp32_values=[float(v) if np.isfinite(v) else str(v) for v in serial])
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({k:report[k] for k in ('decoded_weights','decoded_x','fp64_output','serial_fp32_output')}))


if __name__=='__main__':main()
