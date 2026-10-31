#!/usr/bin/env python3
"""Original unclustered multi verifier, independent chain/tree recurrence and real commit.

Original capacity16 exceeds AMD's64KiB shared-memory limit. The --compact16
option applies the explicit Q/K padding repair before testing that capacity.
This checks single-slot device behavior, not native scheduler integration.
"""
import argparse,ctypes as c,hashlib,json,re
from pathlib import Path
import numpy as np
from driver_probe import Driver
from migrate_ptx import module_text,entry_spans,isolate_module
from gdn_verify_probe import make_case,outputs,reference
from compact_gdn_shared import compact


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--capacities',type=int,nargs='+',choices=(1,2,4,8,16),default=(1,2,4,8));ap.add_argument('--compact16',action='store_true',help='Test explicit capacity16 Q/K padding repair');ap.add_argument('--full-module',type=Path,help='Run matching entry bodies through a prepared complete module');ap.add_argument('--rows',type=int,nargs='+',help='Explicit active-row counts to check partial-capacity masking');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    if 16 in args.capacities and not args.compact16:ap.error('Capacity16 requires --compact16 on this AMD device')
    if args.rows and any(n<1 or n>min(args.capacities) for n in args.rows):ap.error('Rows must be positive and fit every selected capacity')
    report=dict(passed=False,checks=[],scope=__doc__,sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('gdn_verify_probe.py'),Path(__file__).with_name('compact_gdn_shared.py'))});d=None
    try:
        text=module_text(Path(__file__).parents[1]/'recovered-full-v1.38','full-012.ptx.xz');spans=entry_spans(text)
        full=args.full_module.read_text() if args.full_module else None
        if full is not None:report['full_module_sha256']=hashlib.sha256(full.encode()).hexdigest()
        d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so'));report['device']=d.name
        commit_symbol=next(n for n,_,_ in spans if '22deltanet_commit_kernelE' in n)
        commit_source=isolate_module(text,commit_symbol,spans)
        if full is not None:assert isolate_module(full,commit_symbol)==commit_source
        commit_fn,_=d.module((full if full is not None else commit_source).encode(),commit_symbol)
        for capacity in args.capacities:
            symbol=next(n for n,_,_ in spans if f'28deltanet_verify_multi_kernelILi{capacity}ELb0E' in n)
            source=isolate_module(text,symbol,spans);(args.out/f'original-capacity-{capacity}.ptx').write_text(source)
            if capacity==16:
                source,repair=compact(source);report['capacity16_repair']=repair;(args.out/'compact-capacity-16.ptx').write_text(source)
            if full is not None:assert isolate_module(full,symbol)==source
            fn,_=d.module((full if full is not None else source).encode(),symbol)
            for rows in sorted(set(args.rows) if args.rows else {1,capacity}):
                for forest in (False,True):
                    for pos in (0,3):
                        for family in ('zero','ring','random'):
                            arrays=make_case(rows,pos,family);parents=[-1]+[(i-1)//2 for i in range(1,rows)] if forest else None
                            table=arrays[7];table[60]=int(forest);depths=[];masks=[]
                            if forest:
                                for i,parent in enumerate(parents):
                                    depths.append(0 if parent<0 else depths[parent]+1);masks.append((0 if parent<0 else masks[parent])|(1<<i))
                                table[181:181+rows]=parents;table[61:61+rows]=depths;table[301:301+rows]=masks
                            expected_cache,expected,_,_=reference(arrays,rows,pos,parents)
                            path=[];node=rows-1
                            while node>=0:path.append(node);node=parents[node] if forest else node-1
                            path=path[::-1];table[421:421+len(path)]=path
                            selected=[a.copy() for a in arrays];selected[0]=arrays[0][path];selected[1]=arrays[1][path]
                            _,_,expected_state,expected_ring=reference(selected,len(path),pos)
                            data=[a.tobytes() for a in arrays[:7]]+[np.full((rows,48,259),-991,dtype='<f4').tobytes(),np.full((rows,10240),-991,dtype='<f4').tobytes(),bytes([0xa7])*(rows*6144),bytes([0xa7])*(rows*192),table.tobytes()];first=len(d.allocations)
                            try:
                                p=[d.allocate(a) for a in data];params=p+[c.c_int(rows),c.c_int(0),c.c_uint64(int(forest)),c.c_uint64(0)]
                                argv=(c.c_void_p*len(params))(*(c.addressof(v) for v in params))
                                d.call('cuLaunchKernel',fn,48,1,1,256,1,1,32768,None,argv,None);d.call('cuCtxSynchronize')
                                for i in list(range(7))+[11]:assert d.read_checked(p[i])==data[i],('input mutated',i)
                                cache=np.frombuffer(d.read_checked(p[7]),'<f4').reshape(rows,48,259)
                                effective=cache.copy();effective[:,:,:128]*=cache[:,:,258,None];effective[:,:,258]=1
                                error=float(np.max(np.abs(effective-expected_cache)));assert error<.0001,('cache',capacity,rows,forest,pos,family,error)
                                assert d.read_checked(p[8])==arrays[0][:,:10240].tobytes()
                                out=outputs(d.read_checked(p[9]),d.read_checked(p[10]),rows)
                                ratio=float(np.max(np.abs(out-expected)/(.063*np.abs(expected)+.00012)));assert ratio<=1,('output',capacity,rows,forest,pos,family,ratio)
                                saved_cache={i:d.read_checked(p[i]) for i in (7,8,11)}
                                ring_ptr=d.allocate(data[5]);state_ptr=d.allocate(data[6])
                                commit_params=[p[7],p[8],ring_ptr,state_ptr,p[11],c.c_int(len(path)),c.c_int(rows),c.c_int(rows),c.c_uint64(int(forest))]
                                d.launch(commit_fn,commit_params,(48,1,1),block=512);d.call('cuCtxSynchronize')
                                assert d.read_checked(ring_ptr)==expected_ring.tobytes(),('commit ring',capacity,rows,forest)
                                actual=np.frombuffer(d.read_checked(state_ptr),'<f2').reshape(expected_state.shape).astype(np.float64);wanted=expected_state.astype(np.float64)
                                ulp=np.maximum(np.nextafter(expected_state,np.float16(np.inf)).astype(np.float64)-wanted,wanted-np.nextafter(expected_state,np.float16(-np.inf)).astype(np.float64))
                                commit_error=float(np.max(np.abs(actual-wanted)));assert np.all(np.abs(actual-wanted)<=np.maximum(ulp,.00001)),('commit state',capacity,rows,forest,commit_error)
                                for i,before in saved_cache.items():assert d.read_checked(p[i])==before
                                report['checks'].append(dict(capacity=capacity,rows=rows,forest=forest,pos=pos,family=family,parents=parents,selected_path=path,cache_max_absolute_error=error,output_tolerance_ratio=ratio,commit_state_max_absolute_error=commit_error,convolution_ring_exact=True,inputs_and_guards=True))
                            finally:
                                while len(d.allocations)>first:
                                    ptr,_,_=d.allocations.pop();d.call('cuMemFree_v2',ptr)
        report['passed']=True
        if 'capacity16_repair' in report:report['capacity16_repair']['validated']=True
    except BaseException as exc:report['error']=repr(exc);raise
    finally:
        if d:d.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,cases=len(report['checks']))))


if __name__=='__main__':main()
