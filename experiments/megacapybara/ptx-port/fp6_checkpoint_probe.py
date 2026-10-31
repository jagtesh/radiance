#!/usr/bin/env python3
"""FP6 GEMV over genuine drafter FC bytes, independent CPU unpack/FMA.

Reads first and last128row groups of the native FC matrix without modifying
the checkpoint. Controlled FP8 activations; full K25600. Default is the tested
scalar reconstruction; --f16-matrix selects the isolated experimental candidate
without changing the strict oracle. Not serving or performance evidence.
"""
import argparse,ctypes as c,hashlib,json
from pathlib import Path
import numpy as np
from driver_probe import Driver
from lower_fp6_gemv import reconstruct
from lower_mxf_f16 import lower as lower_f16_matrix
from match_gemv_weights import metadata
from migrate_ptx import module_text,entry_spans,isolate_module


def unpack(weights,scales,N,K):
    raw=np.frombuffer(weights,np.uint8);scale=np.frombuffer(scales,np.uint8);dense=np.empty((N,K),'<f4')
    for start in range(0,N,16):
        row,col=np.indices((16,K));tile=(start//16)*(K//128)+col//128
        lane=(row%8)*4+(col%16)//4
        index=(col%128)//32*16+(2*((col%32)//16)+(row//8))*4+col%4
        bit=index*6;offset=tile*1536+lane*48+bit//8
        # Reading a second byte is needed only for codes crossing a byte boundary.
        code=raw[offset].astype(np.uint16);cross=(bit%8)>2
        code[cross]|=raw[offset[cross]+1].astype(np.uint16)<<8
        code=(code>>(bit%8))&63
        exponent=(code&31)>>3;mantissa=code&7
        value=np.where(exponent==0,mantissa/8,(1+mantissa/8)*2.**(exponent.astype(np.int32)-1))
        value*=np.where(code&32,-1,1)
        soff=((start//16)*(K//256)+col//256)*128+((row%8)*4+((col%256)//128)*2+row//8)*4+(col//32)%4
        value*=2.**(scale[soff].astype(np.int32)-127)
        dense[start:start+16]=value
    assert np.all(np.isfinite(dense))
    return dense


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--model',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--f16-matrix',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,checks=[],scope=__doc__,f16_matrix=args.f16_matrix,sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('lower_fp6_gemv.py'),Path(__file__).with_name('lower_mxf_f16.py'))});d=None
    try:
        meta,header_hash,meta_hash=metadata(args.model);w=next(b for b in meta['blobs'] if b['name']=='fc.w');s=next(b for b in meta['blobs'] if b['name']=='fc.s')
        assert w['format']=='e2m3' and w['cols']==25600 and w['rows']>=256
        report.update(model=str(args.model),header_sha256=header_hash,metadata_sha256=meta_hash,weight_blob=w,scale_blob=s)
        text=module_text(Path(__file__).parents[1]/'recovered-full-v1.38','full-015.ptx.xz');spans=entry_spans(text)
        symbol=next(n for n,_,_ in spans if '14mx_gemv_kernelILNS0_8MxFormatE2ELi1EE' in n)
        original=isolate_module(text,symbol,spans)
        source=lower_f16_matrix(original)[0] if args.f16_matrix else reconstruct(original,symbol)
        (args.out/('f16-matrix-entry.ptx' if args.f16_matrix else 'scalar-entry.ptx')).write_text(source)
        d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so'));report['device']=d.name;fn,_=d.module(source.encode(),symbol)
        N=128;K=w['cols'];rng=np.random.default_rng(31882)
        for start in (0,w['rows']-N):
            with args.model.open('rb') as f:
                f.seek(w['offset']+start*K*3//4);weights=f.read(N*K*3//4)
                f.seek(s['offset']+start*K//32);scales=f.read(N*K//32)
            dense=unpack(weights,scales,N,K)
            for batch in (1,8):
                choice=rng.integers(0,4,(batch,K));x=np.array([0,0x38,0x40,0xb8],np.uint8)[choice]
                decoded=np.array([0,1,2,-1],np.float64)[choice]
                # Independently round every product+accumulator to FP32, with
                # original256-K partial sums. These finite dyadic products fit
                # exactly in FP64 before each explicit FP32 rounding.
                total=np.zeros((batch,N),'<f4');partial=total.copy()
                for k in range(K):
                    partial=(partial.astype(np.float64)+decoded[:,k,None]*dense[None,:,k].astype(np.float64)).astype('<f4')
                    if k%256==255:total=(total+partial).astype('<f4');partial.fill(0)
                expected=total
                data=[weights,scales,x.tobytes(),bytes([127])*(batch*K//32),np.zeros(batch*N+2,'<f4').tobytes()];first=len(d.allocations)
                try:
                    p=[d.allocate(v) for v in data];params=p+[c.c_int(v) for v in (batch,N,K,K,0,0)]
                    hashes=[]
                    for replay in range(3):
                        d.launch(fn,params,(1,1,1),block=256);d.call('cuCtxSynchronize')
                        for i in range(4):assert d.read_checked(p[i])==data[i]
                        actual=d.read_checked(p[4]);got=np.frombuffer(actual,'<f4');assert np.all(got[-2:]==0)
                        error=float(np.max(np.abs(got[:-2].reshape(batch,N)-expected)))
                        assert got[:-2].tobytes()==expected.tobytes(),(start,batch,replay,error)
                        hashes.append(hashlib.sha256(actual).hexdigest())
                    report['checks'].append(dict(first_row=start,rows=N,K=K,batch=batch,replays=3,cpu_f32_exact=True,weights_sha256=hashlib.sha256(weights).hexdigest(),scales_sha256=hashlib.sha256(scales).hexdigest(),output_sha256=hashes,inputs_and_guards=True))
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
