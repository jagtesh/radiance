#!/usr/bin/env python3
"""Original compact GDN commit: selected node updates, final half state and convolution ring.

The input cache contains K128,V128,beta,alpha,key_gain per head/node. This
tests commit independently of cache generation. Forest cases select explicit
noncontiguous node indices through original metadata, and do not prove tree
verification or scheduler integration. Native host geometry must be checked
separately before substituting any launch route.
"""
import argparse,ctypes as c,hashlib,json
from pathlib import Path
import numpy as np
from driver_probe import Driver
from migrate_ptx import module_text,entry_spans,isolate_module


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,checks=[],scope=__doc__,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());d=None
    try:
        text=module_text(Path(__file__).parents[1]/'recovered-full-v1.38','full-012.ptx.xz');spans=entry_spans(text)
        symbol=next(n for n,_,_ in spans if '22deltanet_commit_kernelE' in n);source=isolate_module(text,symbol,spans)
        (args.out/'original-entry.ptx').write_text(source)
        d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so'));report['device']=d.name;fn,_=d.module(source.encode(),symbol)
        rng=np.random.default_rng(310122)
        for nodes in (1,4,16):
            for pos in (0,3):
                for forest in (False,True):
                    for keep in sorted({0,1,nodes//2,nodes}):
                        cache=rng.normal(0,.05,(nodes,48,259)).astype('<f4')
                        cache[:,:,256]=rng.uniform(.1,.9,(nodes,48));cache[:,:,257]=rng.uniform(.3,.95,(nodes,48));cache[:,:,258]=rng.choice([.5,1,2],(nodes,48))
                        raw=rng.integers(-32,33,(nodes,10240)).astype('<f4')/32
                        ring=rng.integers(-32,33,(10240,4)).astype('<f4')/32
                        state=rng.normal(0,.05,(48,128,128)).astype('<f2')
                        table=np.zeros(900,dtype='<i4');table[0]=pos;table[30]=keep
                        path=np.arange(nodes)
                        if forest and keep:path[:keep]=np.linspace(0,nodes-1,keep,dtype=int)
                        table[421:421+nodes]=path
                        if forest:table[60]=1
                        expected=state.astype(np.float64);expected_ring=ring.copy()
                        for i,node in enumerate(path[:keep]):
                            record=cache[node].astype(np.float64);k=record[:,:128]*record[:,258,None];v=record[:,128:256]
                            decayed=expected*record[:,257,None,None]
                            error=(v-np.einsum('hkv,hk->hv',decayed,k))*record[:,256,None]
                            expected=(decayed+k[:,:,None]*error[:,None,:]).astype('<f4').astype(np.float64)
                            expected_ring[:,(pos+i)%4]=raw[node]
                        expected=np.clip(expected,-65504,65504).astype('<f2')
                        data=[cache.tobytes(),raw.tobytes(),ring.tobytes(),state.tobytes(),table.tobytes()];first=len(d.allocations)
                        try:
                            p=[d.allocate(v) for v in data]
                            # keep=0 uses the per-slot metadata count (also zero); positive counts are fixed.
                            params=p+[c.c_int(keep),c.c_int(nodes),c.c_int(nodes),c.c_uint64(1 if forest else 0)]
                            d.launch(fn,params,(48,1,1),block=512);d.call('cuCtxSynchronize')
                            for i in (0,1,4):assert d.read_checked(p[i])==data[i]
                            actual=np.frombuffer(d.read_checked(p[3]),'<f2').reshape(state.shape)
                            error=float(np.max(np.abs(actual.astype(np.float64)-expected.astype(np.float64))))
                            # Half rounding can straddle one last-bit boundary after a different FP32 reduction order.
                            upper=np.nextafter(expected,np.float16(np.inf)).astype(np.float64)-expected.astype(np.float64)
                            lower=expected.astype(np.float64)-np.nextafter(expected,np.float16(-np.inf)).astype(np.float64)
                            limit=np.maximum(np.maximum(upper,lower),.00001)
                            difference=np.abs(actual.astype(np.float64)-expected);ratio=difference/limit
                            if not np.all(ratio<=1):
                                index=np.unravel_index(np.argmax(ratio),ratio.shape);report['failure_detail']=dict(nodes=nodes,pos=pos,forest=forest,keep=keep,index=list(map(int,index)),actual=float(actual[index]),expected=float(expected[index]),limit=float(limit[index]),ratio=float(ratio[index]),gain=float(cache[0,index[0],258]))
                            assert np.all(ratio<=1),(nodes,pos,forest,keep,error)
                            assert d.read_checked(p[2])==expected_ring.tobytes(),('ring',nodes,pos,forest,keep)
                            if keep==0:assert d.read_checked(p[3])==data[3]
                            report['checks'].append(dict(nodes=nodes,pos=pos,forest_metadata=forest,keep=keep,state_max_absolute_error=error,state_within_one_half_ulp_or_1e_5=True,ring_exact=True,cache_inputs_and_guards=True))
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
