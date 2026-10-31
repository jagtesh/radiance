#!/usr/bin/env python3
"""Execute original unclustered recurrent PTX with a dense independent CPU reference.

No engine patch/substitution. Tests the original native wrapper's one-token-at-a-
time launch contract, state rounding, convolution ring, and quantized outputs.
CPU transcendental/reduction arithmetic is independent FP64; comparisons are
bounded numerical checks, not an assertion of exact NVIDIA instruction parity.
Run only under /tmp/radiance-gpu-experiments.lock.
"""
import argparse,ctypes as c,hashlib,json,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parents[1]/'ptx-port'))
from driver_probe import Driver
from migrate_ptx import module_text,entry_spans,isolate_module

ROOT=Path(__file__).resolve().parents[3]
F32=lambda a:np.asarray(a,dtype='<f4')

def dense_step(x,gates,weights,A,bias,ring,state,pos):
    # Mathematical Gated DeltaNet recurrence; independent of PTX lane mapping.
    idx=(pos+np.arange(1,4))%4
    conv=np.sum(ring[:,idx].astype(np.float64)*weights[:,:3],axis=1)+x[:10240].astype(np.float64)*weights[:,3]
    activation=conv/(1+np.exp(-conv))
    ring[:,pos%4]=x[:10240]
    q=activation[:2048].reshape(16,128);k=activation[2048:4096].reshape(16,128)
    q=q/np.sqrt(np.sum(q*q,axis=1,keepdims=True)+1e-6)/np.sqrt(128.)
    k=k/np.sqrt(np.sum(k*k,axis=1,keepdims=True)+1e-6)
    q=np.repeat(q,3,axis=0);k=np.repeat(k,3,axis=0)
    v=activation[4096:10240].reshape(48,128)
    alpha=np.exp(-np.exp(A.astype(np.float64))*np.logaddexp(0,gates[:48].astype(np.float64)+bias))
    beta=1/(1+np.exp(-gates[48:].astype(np.float64)))
    decayed=state.astype(np.float64)*alpha[:,None,None]
    error=(v-np.einsum('hkv,hk->hv',decayed,k))*beta[:,None]
    updated=decayed+k[:,:,None]*error[:,None,:]
    out=np.einsum('hkv,hk->hv',updated,q)
    out=out/np.sqrt(np.mean(out*out,axis=1,keepdims=True)+1e-6)
    z=x[10240:].astype(np.float64).reshape(48,128)
    out*=z/(1+np.exp(-z))
    return np.clip(updated,-65504,65504).astype('<f2'),out.reshape(-1)

def fp8_decode(codes):
    sign=np.where(codes&128,-1.,1.);mag=codes&127;e=mag>>3;m=mag&7
    return sign*np.where(e==0,m/512.,(1+m/8)*np.exp2(e.astype(float)-7))

def outputs(raw,scale,rows):
    codes=np.frombuffer(raw,np.uint8).reshape(rows,6144)
    sc=np.frombuffer(scale,np.uint8).reshape(rows,192)
    assert not np.any((codes&127)==127),'nonfinite FP8 output'
    assert not np.any(sc==255),'nonfinite scale'
    return fp8_decode(codes)*np.repeat(np.exp2(sc.astype(float)-127),32,axis=1)

def make_case(rows,pos,family):
    rng=np.random.default_rng(0x19ab+rows*19+pos)
    x=F32(rng.uniform(-.5,.5,(rows,16384)))
    gates=F32(rng.uniform(-.5,.5,(rows,96)))
    weights=F32(rng.uniform(-.25,.25,(10240,4)))
    A=F32(rng.uniform(-1,0,48));bias=F32(rng.uniform(-.3,.3,48))
    ring=F32(rng.uniform(-.5,.5,(10240,4)))
    state=np.asarray(rng.uniform(-.02,.02,(48,128,128)),dtype='<f2')
    if family=='zero':
        x[:]=0;gates[:]=0;weights[:]=0;A[:]=0;bias[:]=0;ring[:]=0
        state[:]=np.asarray(rng.integers(-16,17,state.shape)/1024,dtype='<f2')
    elif family=='ring':
        x[:,:4096]=0;x[:,10240:]=0;ring[:4096]=0
        A[:]=0;bias[:]=0;gates[:]=0
    table=np.full(900,-717,dtype='<i4');table[0]=pos;table[15]=0
    return [x,gates,weights,A,bias,ring,state,table]

def run_case(d,fn,rows,pos,family,adapter=None):
    arrays=make_case(rows,pos,family);x,gates,weights,A,bias,ring,state,table=arrays
    initial=[v.tobytes() for v in arrays]
    ring_ref=ring.copy();state_ref=state.copy();expected=[]
    for i in range(rows):
        state_ref,out=dense_step(x[i],gates[i],weights,A,bias,ring_ref,state_ref,pos+i);expected.append(out)
    raw=initial[:7]+[bytes([0xa7])*(rows*6144),bytes([0xa7])*(rows*192),initial[7]]
    ptrs=[d.allocate(v) for v in raw]
    params=ptrs[:10]+[c.c_int(0),c.c_int(rows),c.c_uint64(0),c.c_uint64(0)]
    try:
        for i in range(rows):
            params[10]=c.c_int(i)
            d.launch(fn,params,(48,1,1),block=512)
        d.call('cuCtxSynchronize')
        gotraw=[d.read_checked(v) for v in ptrs]
        if adapter:
            target,stream,extended=adapter
            baseline=gotraw
            for ptr,data in zip(ptrs,raw):
                host=c.create_string_buffer(data);d.call('cuMemcpyHtoD_v2',ptr,host,len(data))
            chunk=ptrs[:7]+[c.c_uint64(0),c.c_uint64(0)]+ptrs[7:]+[c.c_int(rows),c.c_int(0),c.c_uint64(0),c.c_uint64(0)]
            capacity=1
            while capacity<rows:capacity*=2
            if extended:
                class Config(c.Structure):
                    _fields_=[(n,c.c_uint) for n in ('gx','gy','gz','bx','by','bz','shared')]+[('stream',c.c_void_p),('attrs',c.c_void_p),('nattrs',c.c_uint)]
                ignored_attribute=c.create_string_buffer(64)
                cfg=Config(96 if capacity==16 else 192,1,1,512 if capacity==16 else 256,1,1,0,stream,c.addressof(ignored_attribute),0)
                parameters=(c.c_void_p*len(chunk))(*[c.addressof(v) for v in chunk])
                d.call('cuLaunchKernelEx',c.byref(cfg),target,parameters,None)
            else:d.launch(target,chunk,(96 if capacity==16 else 192,1,1),block=512 if capacity==16 else 256,stream=stream)
            d.call('cuCtxSynchronize');gotraw=[d.read_checked(v) for v in ptrs]
            assert gotraw==baseline,'Adapter output/state differs from direct original sequence'
            # chunk_step also invokes ring_update after the chunk. It must be
            # idempotent after the faithful sequential replacement.
            ringfn=d._ring_function
            d.launch(ringfn,[ptrs[0],ptrs[5],ptrs[9],c.c_int(0),c.c_int(rows)],(40,1,1),block=256,stream=stream)
            d.call('cuCtxSynchronize')
            assert d.read_checked(ptrs[5])==gotraw[5],'native post-chunk ring update changes final history'

        for i in (0,1,2,3,4,9):assert gotraw[i]==raw[i],('immutable input',i)
        assert gotraw[5]==ring_ref.tobytes(),'convolution ring differs'
        gotstate=np.frombuffer(gotraw[6],'<f2').reshape(state.shape).astype(float)
        assert np.isfinite(gotstate).all()
        difference=abs(gotstate-state_ref.astype(float));state_max=float(difference.max())
        gotout=outputs(gotraw[7],gotraw[8],rows);refout=np.asarray(expected)
        out_error=abs(gotout-refout)
        # An FP8 value has <=1/16 relative rounding error in its normal range.
        # Add a tight absolute margin for independent trans/reduction arithmetic.
        limit=.063*abs(refout)+.00012
        state_limit=.00004+.002*abs(state_ref.astype(float))
        item=dict(rows=rows,position=pos,family=family,state_max_abs_error=state_max,
                  output_max_abs_error=float(out_error.max()),
                  max_output_tolerance_ratio=float(np.max(out_error/limit)),
                  max_state_tolerance_ratio=float(np.max(difference/state_limit)),
                  convolution_ring_exact=True,immutable_inputs_and_guards=True)
        assert np.all(difference<=state_limit),item
        assert np.all(out_error<=limit),item
        if family=='zero':
            assert gotraw[6]==state_ref.tobytes(),('zero-state not exact',item)
            assert not np.any(gotout),('zero output',item)
            item['state_and_output_exact']=True
        return dict(item,passed=True,adapter_bit_exact_to_original=bool(adapter),native_post_ring_update_idempotent=bool(adapter))
    finally:
        for ptr in ptrs:
            base=ptr.value-256;d.call('cuMemFree_v2',base)
            d.allocations[:]=[a for a in d.allocations if a[0]!=base]

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--quick',action='store_true');ap.add_argument('--adapter',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    recovered=ROOT/'experiments/megacapybara/recovered-full-v1.38'
    source=module_text(recovered,'full-012.ptx.xz')
    symbol,= [n for n,a,b in entry_spans(source) if '21deltanet_fused_kernel' in n]
    import re
    chunk_body=next(source[a:b] for n,a,b in entry_spans(source) if '28deltanet_verify_chunk_kernelILi16ELb1EE' in n)
    rowreg=re.search(r'ld.param.u32 (\%r[0-9]+), \[[^\n]*_param_12\];',chunk_body)[1]
    assert re.search(r'setp.gt.s32 \%p[0-9]+, '+re.escape(rowreg)+r', 0;',chunk_body), 'Original PTX does not confirm count at argument12'
    ptx=isolate_module(source,symbol);(args.out/'original-isolated.ptx').write_text(ptx)
    report=dict(passed=False,scope=__doc__,symbol=symbol,source_ptx_sha256=hashlib.sha256(ptx.encode()).hexdigest(),
        probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),entries=[],
        native_function='kernels::deltanet_fused@0x402400',launch=dict(grid=[48,1,1],block=[512,1,1],dynamic_shared_bytes=0),
        limitations=['No clustered chunk execution comparison','FP64 dense oracle uses different transcendental/reduction arithmetic',
        'Single sequence, positive fixed row count, slot offset zero, activation mode FP8 only'])
    d=None
    try:
        d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so'));fn,elapsed=d.module(ptx.encode(),symbol)
        report.update(device=d.name,module_load_seconds=elapsed)
        adapter_functions={};stream=c.c_void_p()
        if args.adapter:
            signatures={'cuLibraryLoadData':[c.POINTER(c.c_void_p),c.c_void_p,c.c_void_p,c.c_void_p,c.c_uint,c.c_void_p,c.c_void_p,c.c_uint],
                'cuLibraryGetKernel':[c.POINTER(c.c_void_p),c.c_void_p,c.c_char_p],'cuKernelGetFunction':[c.POINTER(c.c_void_p),c.c_void_p],
                'cuLaunchKernelEx':[c.c_void_p,c.c_void_p,c.POINTER(c.c_void_p),c.c_void_p]}
            for n,s in signatures.items():
                f=getattr(d.lib,n);f.argtypes=s;f.restype=c.c_int;d.api[n]=f
            data=c.create_string_buffer(Path('/tmp/mc-unchanged-translators/fatbins/fatbin-12.bin').read_bytes())
            library=c.c_void_p();option=c.c_int(1)
            d.call('cuLibraryLoadData',c.byref(library),data,None,None,0,c.byref(option),None,1)
            for name,a,b in entry_spans(source):
                import re
                m=re.search(r'28deltanet_verify_chunk_kernelILi(1|2|4|8|16)ELb1EE',name)
                if not m:continue
                kernel=c.c_void_p();function=c.c_void_p();d.call('cuLibraryGetKernel',c.byref(kernel),library,name.encode());d.call('cuKernelGetFunction',c.byref(function),kernel)
                adapter_functions[int(m[1])]=function
            d.call('cuStreamCreate',c.byref(stream),1)
            ringname,=[n for n,a,b in entry_spans(source) if '23conv_ring_update_kernel' in n]
            d._ring_function,_=d.module(isolate_module(source,ringname).encode(),ringname)

        for family in ('zero','ring','random'):
            for rows in ((1,2) if args.quick else ((1,2,3,4,5,8,9,16) if args.adapter else (1,2,9,16))):
                for pos in ((0,) if args.quick else (0,3)):
                    capacity=1
                    while capacity<rows:capacity*=2
                    adapter=(adapter_functions[capacity],stream,pos==3) if args.adapter else None
                    item=run_case(d,fn,rows,pos,family,adapter);report['entries'].append(item)
                    print(json.dumps(item),flush=True)
                    (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
        report['passed']=True
    except BaseException as exc:report['error']=repr(exc);raise
    finally:
        if d:d.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,cases=len(report['entries']))))
if __name__=='__main__':main()
