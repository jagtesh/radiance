#!/usr/bin/env python3
"""Original unclustered chain verifier: compact caches and independent recurrence.

The --commit option also consumes the actual GPU cache in original commit.
No forest execution claim. Static original host launch at
0x406763/0x406780 selects512threads/grid48 for this14-argument kernel.
Initial half state and convolution ring must remain unchanged; verification
writes per-node normalized K, activated V, gates and raw convolution history.
"""
import argparse,ctypes as c,hashlib,json,sys
from pathlib import Path
import numpy as np
from driver_probe import Driver
from migrate_ptx import module_text,entry_spans,isolate_module
sys.path.insert(0,str(Path(__file__).parents[1]/'unchanged-engine-translators'))
from fused_sequence_probe import make_case,outputs


def reference(arrays,rows,pos,parents=None):
    x,gates,w,A,bias,ring,state,table=arrays
    state=state.astype(np.float64);ring=ring.astype(np.float64).copy();cache=[];result=[]
    initial_state=state.copy();initial_ring=ring.copy();states=[];rings=[];depths=[]
    for i in range(rows):
        depth=i
        if parents is not None:
            parent=parents[i];assert -1<=parent<i
            state=initial_state.copy() if parent<0 else states[parent].copy()
            ring=initial_ring.copy() if parent<0 else rings[parent].copy()
            depth=0 if parent<0 else depths[parent]+1
        conv=(ring[:,(pos+depth+np.arange(1,4))%4]*w[:,:3]).sum(axis=1)+x[i,:10240]*w[:,3]
        act=conv/(1+np.exp(-conv));ring[:,(pos+depth)%4]=x[i,:10240]
        q=act[:2048].reshape(16,128);k=act[2048:4096].reshape(16,128)
        q=q/np.sqrt((q*q).sum(axis=1,keepdims=True)+1e-6)/np.sqrt(128)
        k=k/np.sqrt((k*k).sum(axis=1,keepdims=True)+1e-6)
        q=np.repeat(q,3,axis=0);k=np.repeat(k,3,axis=0);v=act[4096:10240].reshape(48,128)
        alpha=np.exp(-np.exp(A.astype(np.float64))*np.logaddexp(0,gates[i,:48].astype(np.float64)+bias))
        beta=1/(1+np.exp(-gates[i,48:].astype(np.float64)))
        cache.append(np.concatenate((k,v,beta[:,None],alpha[:,None],np.ones((48,1))),axis=1))
        decayed=state*alpha[:,None,None]
        error=(v-np.einsum('hkv,hk->hv',decayed,k))*beta[:,None]
        # Verification retains FP32 state across all nodes; half conversion is a later commit.
        state=(decayed+k[:,:,None]*error[:,None,:]).astype('<f4').astype(np.float64)
        if parents is not None:states.append(state.copy());rings.append(ring.copy());depths.append(depth)
        out=np.einsum('hkv,hk->hv',state,q)
        out/=np.sqrt((out*out).mean(axis=1,keepdims=True)+1e-6)
        z=x[i,10240:].astype(np.float64).reshape(48,128);out*=z/(1+np.exp(-z));result.append(out.reshape(-1))
    return np.asarray(cache,dtype='<f4'),np.asarray(result),np.clip(state,-65504,65504).astype('<f2'),ring.astype('<f4')


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--commit',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    helper=Path(__file__).parents[1]/'unchanged-engine-translators/fused_sequence_probe.py'
    report=dict(passed=False,checks=[],scope=__doc__,source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),helper)});d=None
    try:
        text=module_text(Path(__file__).parents[1]/'recovered-full-v1.38','full-012.ptx.xz');spans=entry_spans(text)
        symbol=next(n for n,_,_ in spans if '22deltanet_verify_kernelE' in n);source=isolate_module(text,symbol,spans)
        (args.out/'original-entry.ptx').write_text(source)
        d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so'));report['device']=d.name;fn,_=d.module(source.encode(),symbol)
        commit_fn=None
        if args.commit:
            commit_symbol=next(n for n,_,_ in spans if '22deltanet_commit_kernelE' in n)
            commit_source=isolate_module(text,commit_symbol,spans);(args.out/'commit-entry.ptx').write_text(commit_source)
            commit_fn,_=d.module(commit_source.encode(),commit_symbol)
        for rows in (1,2,9,16):
            for pos in (0,3):
                for family in ('zero','ring','random'):
                    arrays=make_case(rows,pos,family);expected_cache,expected,expected_state,expected_ring=reference(arrays,rows,pos)
                    data=[a.tobytes() for a in arrays[:7]]+[np.full((rows,48,259),-991,dtype='<f4').tobytes(),np.full((rows,10240),-991,dtype='<f4').tobytes(),bytes([0xa7])*(rows*6144),bytes([0xa7])*(rows*192),arrays[7].tobytes()]
                    first=len(d.allocations)
                    try:
                        p=[d.allocate(a) for a in data];params=p+[c.c_int(rows),c.c_uint64(0)]
                        d.launch(fn,params,(48,1,1),block=512);d.call('cuCtxSynchronize')
                        for i in list(range(7))+[11]:assert d.read_checked(p[i])==data[i],('input mutated',i)
                        cache=np.frombuffer(d.read_checked(p[7]),'<f4').reshape(rows,48,259)
                        error=float(np.max(np.abs(cache-expected_cache)));assert error<.0001,(rows,pos,family,'cache',error)
                        assert d.read_checked(p[8])==arrays[0][:,:10240].tobytes()
                        out=outputs(d.read_checked(p[9]),d.read_checked(p[10]),rows)
                        limit=.063*np.abs(expected)+.00012;ratio=float(np.max(np.abs(out-expected)/limit))
                        assert ratio<=1,(rows,pos,family,'quantized output',ratio)
                        commit_error=None
                        if commit_fn:
                            saved_cache=[d.read_checked(p[j]) for j in (7,8,11)]
                            ring_ptr=d.allocate(data[5]);state_ptr=d.allocate(data[6])
                            commit_params=[p[7],p[8],ring_ptr,state_ptr,p[11],c.c_int(rows),c.c_int(rows),c.c_int(rows),c.c_uint64(0)]
                            d.launch(commit_fn,commit_params,(48,1,1),block=512);d.call('cuCtxSynchronize')
                            assert d.read_checked(ring_ptr)==expected_ring.tobytes()
                            committed=np.frombuffer(d.read_checked(state_ptr),'<f2').reshape(expected_state.shape).astype(np.float64)
                            wanted=expected_state.astype(np.float64)
                            ulp=np.maximum(np.nextafter(expected_state,np.float16(np.inf)).astype(np.float64)-wanted,wanted-np.nextafter(expected_state,np.float16(-np.inf)).astype(np.float64))
                            commit_error=float(np.max(np.abs(committed-wanted)))
                            assert np.all(np.abs(committed-wanted)<=np.maximum(ulp,.00001)),('joined commit',rows,pos,family,commit_error)
                            for j,before in zip((7,8,11),saved_cache):assert d.read_checked(p[j])==before
                        report['checks'].append(dict(rows=rows,pos=pos,family=family,compact_cache_max_absolute_error=error,quantized_output_tolerance_ratio=ratio,joined_commit_state_max_absolute_error=commit_error,raw_convolution_cache_exact=True,inputs_immutable=True,guards=True))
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
