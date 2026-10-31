#!/usr/bin/env python3
"""Whole recovered small GEMV kernels: constant quantized weights, varying FP8 X.

This exercises the real packing/unpacking, shared staging, loop, split-K,
output layout and lowered arithmetic. It does not validate arbitrary weight
layouts or end-to-end engine quality.
"""
import argparse, ctypes as c, hashlib, json, re
from pathlib import Path
import numpy as np
from driver_probe import Driver
from lower_mxf import lower
from lower_fp6_gemv import reconstruct
from lower_mxf_f16 import lower as lower_f16_matrix
from migrate_ptx import module_text, entry_spans, isolate_module


def varying_quant_weights(N,K,rng,fmt,constant=None):
    codes=rng.integers(0,64 if fmt in (2,3) else 16,(N,K),dtype=np.uint8)
    if constant is not None:codes[:]={2:{0:0,1:8,-1:40},3:{0:0,1:12,-1:44}}[fmt][constant]
    rows,cols=np.indices((N,K));lane=(rows%8)*4+(cols%16)//4
    half=(rows%16)//8
    if fmt==1:
        tile=(rows//16)*(K//64)+cols//64;word=(cols%64)//16
        nibble=half*4+cols%4;offset=tile*512+lane*16+word*4+nibble//2
        packed=np.zeros(N*K//2,dtype=np.uint8)
        np.bitwise_or.at(packed,offset.ravel(),(codes<<((nibble%2)*4)).astype(np.uint8).ravel())
    elif fmt in (2,3):
        # Six-bit native tiles:16 rows x128 columns,48 bytes per lane.
        # Each lane packs four consecutive m16n8k32 A fragments (16 codes each).
        tile=(rows//16)*(K//128)+cols//128
        word=2*((cols%32)//16)+half
        bit=((cols%128)//32*16+word*4+cols%4)*6
        offset=tile*1536+lane*48+bit//8
        encoded=codes.astype(np.uint16)<<(bit%8)
        packed=np.zeros(N*K*3//4,dtype=np.uint8)
        np.bitwise_or.at(packed,offset.ravel(),encoded.astype(np.uint8).ravel())
        high=(encoded>>8).astype(np.uint8);mask=high!=0
        np.bitwise_or.at(packed,(offset[mask]+1).ravel(),high[mask].ravel())
    else:
        # Native FP8 groups two MMA K=32 tiles in each lane's 32-byte load.
        tile=(rows//16)*(K//64)+cols//64;word=2*((cols%32)//16)+half
        offset=tile*1024+lane*32+(cols%64//32)*16+word*4+cols%4
        fp8=np.array([0,0x30,0x38,0x3c,0x40,0x44,0x48,0x4c,0x80,0xb0,0xb8,0xbc,0xc0,0xc4,0xc8,0xcc],dtype=np.uint8)
        packed=np.zeros(N*K,dtype=np.uint8);packed[offset.ravel()]=fp8[codes].ravel()
    scales=rng.integers(125,130,(N,K//32),dtype=np.uint8) if constant is None else np.full((N,K//32),127,dtype=np.uint8)
    sr,sk=np.indices(scales.shape);slane=(sr%8)*4+(sk%8)//4*2+(sr%16)//8
    soff=((sr//16)*(K//256)+sk//8)*128+slane*4+sk%4
    sdata=np.zeros(N*K//32,dtype=np.uint8);sdata[soff.ravel()]=scales.ravel()
    table=np.array([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],dtype='<f4')
    if fmt in (2,3):
        raw=np.arange(64);mantissa_bits=3 if fmt==2 else 2;bias=1 if fmt==2 else 3
        exponent=(raw&31)>>mantissa_bits;mantissa=raw&((1<<mantissa_bits)-1)
        table=np.where(raw&32,-1,1)*np.where(exponent==0,mantissa*2.**(1-bias-mantissa_bits),(1+mantissa/2.**mantissa_bits)*2.**(exponent-bias))
    dense=table[codes]*np.repeat(2.**(scales.astype(np.int32)-127),32,axis=1)
    return packed.tobytes(),sdata.tobytes(),dense.astype('<f4')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--full-tile',action='store_true',help='Test actual M=8/16 instead of M=1/2')
    ap.add_argument('--formats',type=int,nargs='+',choices=(1,2,3,4),default=(1,4))
    ap.add_argument('--expand-funnels',action='store_true',help='Diagnostic: expand constant FP6 funnel shifts')
    ap.add_argument('--scalar-fp6',action='store_true',help='Independent scalar FP6 reconstruction over original native packing')
    ap.add_argument('--long-k',action='store_true',help='Use the native drafter FC inner dimension 25600, full and split K')
    ap.add_argument('--varied-activation-scales',action='store_true',help='Vary FP8 activation block scales independently of weight scales')
    ap.add_argument('--f16-matrix',action='store_true',help='Experimental two-FP16-matrix MXF reconstruction; never changes active payloads')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    if args.scalar_fp6 and any(fmt not in (2,3) for fmt in args.formats):ap.error('--scalar-fp6 requires --formats 2 and/or 3')
    if args.scalar_fp6 and args.f16_matrix:ap.error('--scalar-fp6 and --f16-matrix select different reconstructions')
    report=dict(passed=False,checks=[],scope=__doc__,scalar_fp6=args.scalar_fp6,f16_matrix=args.f16_matrix,varied_activation_scales=args.varied_activation_scales,sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('lower_mxf.py'),Path(__file__).with_name('lower_fp6_gemv.py'),Path(__file__).with_name('lower_mxf_f16.py'))})
    d=None
    try:
        text=module_text(Path(__file__).parents[1]/'recovered-full-v1.38','full-015.ptx.xz');spans=entry_spans(text)
        d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so'));report['device']=d.name
        rng=np.random.default_rng(317541)
        for fmt in args.formats:
            for group in (1,2):
                batch=8*group if args.full_tile else group
                symbol=next(n for n,_,_ in spans if re.search(f'14mx_gemv_kernelILNS0_8MxFormatE{fmt}ELi{group}EE',n))
                source=isolate_module(text,symbol,spans)
                if args.expand_funnels:
                    constants=dict(re.findall(r'mov.b32\s+(%\w+),\s*(16|24);',source))
                    def expand(m):
                        dest,lo,hi,shift=m.groups();n=int(constants[shift])
                        return '{ .reg .b32 %funnel_lo,%funnel_hi; shr.u32 %funnel_lo, '+lo+', '+str(n)+'; shl.b32 %funnel_hi, '+hi+', '+str(32-n)+'; or.b32 '+dest+', %funnel_lo, %funnel_hi; }'
                    source=re.sub(r'shf.r.wrap.b32\s+(%\w+),\s*(%\w+),\s*(%\w+),\s*(%\w+);',expand,source)
                if args.scalar_fp6:lowered,count=reconstruct(source,symbol),0
                elif args.f16_matrix:lowered,count=lower_f16_matrix(source)
                else:lowered,count=lower(source)
                (args.out/f'format-{fmt}-batch-{batch}.ptx').write_text(lowered);fn,_=d.module(lowered.encode(),symbol)
                shapes=((128,25600,25600),(128,25600,512)) if args.long_k else ((128,256,256),(256,512,512),(128,512,256))
                for N,K,split in shapes:
                    for weight in (0,1,-1,'varying'):
                        # All encoded cells equal; no assumption about row/block swizzling.
                        if weight=='varying':weights,wscale,dense=varying_quant_weights(N,K,rng,fmt)
                        elif fmt in (2,3):weights,wscale,dense=varying_quant_weights(N,K,rng,fmt,weight)
                        else:
                            wcode={1:{0:0,1:0x22,-1:0xaa},4:{0:0,1:0x38,-1:0xb8}}[fmt][weight]
                            weights=bytes([wcode])*(N*K//(2 if fmt==1 else 1))
                            wscale=bytes([127])*(N*K//32)
                        choices=np.array([0,0x38,0x40,0xb8],dtype=np.uint8);v=rng.integers(0,4,(batch,K));x=choices[v]
                        xscale=bytes([127])*(batch*K//32)
                        decoded=np.array([0,1,2,-1],dtype='<f4')[v]
                        if args.varied_activation_scales:
                            sx=rng.integers(125,130,(batch,K//32),dtype=np.uint8)
                            xscale=sx.tobytes()
                            decoded*=np.repeat(2.**(sx.astype(np.int32)-127),32,axis=1).astype('<f4')
                        if weight=='varying':expected=(decoded.astype(np.float64)@dense.astype(np.float64).T).astype('<f4')
                        else:expected=np.repeat((decoded.sum(axis=1)*weight)[:,None],N,axis=1)
                        data=[weights,wscale,x.tobytes(),xscale,np.zeros(batch*N+2,dtype='<f4').tobytes()];first=len(d.allocations)
                        try:
                            pointers=[d.allocate(v) for v in data];parameters=pointers+[c.c_int(v) for v in (batch,N,K,split,int(split<K),0)]
                            d.launch(fn,parameters,((N//128)*(K//split),1,1),block=256);d.call('cuCtxSynchronize')
                            for i in range(4):assert d.read_checked(pointers[i])==data[i]
                            got=np.frombuffer(d.read_checked(pointers[4]),'<f4');assert np.all(got[-2:]==0)
                            if got[:-2].tobytes()!=expected.tobytes():
                                report['failure_detail']=dict(actual_first_column=got[:-2].reshape(batch,N)[:,0].tolist(),expected_first_column=expected[:,0].tolist(),max_absolute_error=float(np.max(np.abs(got[:-2].reshape(batch,N)-expected))),bit_mismatches=int(np.count_nonzero(got[:-2].view('<u4')!=expected.ravel().view('<u4'))),locations=[dict(row=int(r),col=int(k),actual=float(got[:-2].reshape(batch,N)[r,k]),expected=float(expected[r,k])) for r,k in np.argwhere(got[:-2].reshape(batch,N)!=expected)[:24]])
                                for index,payload in enumerate(data):(args.out/f'failure-input-{index}.bin').write_bytes(payload)
                                (args.out/'failure-expected.bin').write_bytes(expected.tobytes())
                                report['failure_replays']=[]
                                for replay in range(3):
                                    d.launch(fn,parameters,((N//128)*(K//split),1,1),block=256);d.call('cuCtxSynchronize')
                                    raw=d.read_checked(pointers[4]);again=np.frombuffer(raw,'<f4')[:-2].reshape(batch,N)
                                    report['failure_replays'].append(dict(sha256=hashlib.sha256(raw).hexdigest(),max_absolute_error=float(np.max(np.abs(again-expected))),locations=np.argwhere(again!=expected).tolist()))
                            assert got[:-2].tobytes()==expected.tobytes(),(fmt,batch,N,K,split,weight,got[:8].tolist(),expected[0,0].item())
                            report['checks'].append(dict(format=fmt,batch=batch,N=N,K=K,split=split,weight=weight,cpu_exact=True,guards_and_inputs=True))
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
