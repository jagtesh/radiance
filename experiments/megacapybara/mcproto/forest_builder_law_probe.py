#!/usr/bin/env python3
"""Recovered tree construction plus RRS: completed two-token joint laws.

Every sequence emits two target-distributed tokens, then deterministic EOS.
Actual admitted topology, without-replacement child ordering, conditional Q,
RRS decisions and fallback sampling are exercised together. This finite model
is a correctness gate, not evidence of native scheduler integration.
"""
import argparse
from array import array
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import random
from forest_law_probe import Driver, packed, probabilities, ROOT


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plugin',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--trials',type=int,default=65536)
    args=ap.parse_args()
    if args.trials<16384:ap.error('at least 16384 completed trials required')
    args.out.mkdir(parents=True,exist_ok=False)
    files=[Path(__file__),Path(__file__).with_suffix('.hip'),args.plugin,
           ROOT/'experiments/megacapybara/ptx-port/forest_support.hip',
           ROOT/'experiments/megacapybara/ptx-port/forest_proposal.h',
           ROOT/'core/sched/forest.h',
           ROOT/'experiments/megacapybara/mcproto/rrs_probe.hip']
    report={'passed':False,'scope':__doc__,'checks':[],
            'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    driver=None
    try:
        driver=Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'),hip_mode=True)
        report['device']=driver.name
        lib=c.CDLL(str(args.plugin.resolve()))
        for name in ('mc_forest_law_build','mc_forest_law_prepare','mc_forest_law_finish'):
            getattr(lib,name).argtypes=[c.POINTER(c.c_uint64),c.c_int,c.c_int,c.c_void_p]
        lib.mcrrs_launch.argtypes=[c.POINTER(c.c_uint64),c.c_int,c.c_void_p]
        p0=[((i*7)%17-8)*.125 for i in range(16)]
        p1=[[((i*5+prev*3)%19-9)*.125 for i in range(16)] for prev in range(16)]
        expected=[a*b for a,row in zip(probabilities(p0),p1) for b in probabilities(row)]
        ordered=[sorted(range(16),key=lambda i:(-p[i],i)) for p in [p0]+p1]
        target_logits=packed('f',(p[i] if j<16 else 0 for p,ids in zip([p0]+p1,ordered)
                                  for j,i in enumerate(ids+[0]*112)))
        target_ids=packed('i',(i for ids in ordered for i in ids+[0]*112))
        for nodes in (8,16):
            for topology in ('broad','deep','mixed','restricted'):
                if topology=='broad':
                    q0=[((i*3)%13-6)*.125 for i in range(16)]
                    q1=[[((i*11+prev*7)%23-11)*.125 for i in range(16)] for prev in range(16)]
                elif topology=='deep':
                    q0=[3. if i==0 else -2. for i in range(16)]
                    q1=[[3. if i==(prev*7+3)%16 else -1. for i in range(16)] for prev in range(16)]
                elif topology=='mixed':
                    q0=[2. if i<2 else -.5 for i in range(16)]
                    q1=[[2. if i in (prev,(prev+1)%16) else -.5 for i in range(16)] for prev in range(16)]
                else:
                    q0=[1000. if i==0 else -1000. for i in range(16)]
                    q1=[[1000. if i==(prev+1)%16 else -1000. for i in range(16)] for prev in range(16)]
                lattice=q0*16+[v for _ in range(6) for row in q1 for v in row]
                rng=random.Random(0x150+nodes*31+len(topology))
                counts=[0]*256;root_accepts=0;root_children={};depths={};node_counts={}
                for start in range(0,args.trials,4096):
                    n=min(4096,args.trials-start);begin=len(driver.allocations)
                    raw=[packed('f',lattice),packed('i',list(range(16))*7),
                         packed('Q',(rng.getrandbits(64) for _ in range(n))),
                         bytes(n*700*4),packed('i',[-991]*(n*16)),packed('i',[-991]*(n*48)),
                         bytes(n*128*4),bytes(n*128*4),bytes(n*16*8),bytes(n*16*4),
                         bytes(n*16*4),bytes(n*4*4),
                         packed('Q',(rng.getrandbits(64) for _ in range(n*36))),
                         bytes(n*3*4),bytes(n*128*8),target_logits,target_ids,packed('i',[-991]*(n*4))]
                    ptr=[driver.allocate(v) for v in raw]
                    carrier=(c.c_uint64*18)(*(p.value for p in ptr))
                    assert lib.mc_forest_law_build(carrier,n,nodes,None)==0
                    for stage in range(2):
                        assert lib.mc_forest_law_prepare(carrier,n,stage,None)==0
                        rrs=(c.c_uint64*9)(ptr[6].value,ptr[7].value,ptr[8].value,ptr[9].value,
                            ptr[10].value,ptr[11].value,ptr[12].value+stage*n*18*8,
                            ptr[13].value,ptr[14].value)
                        assert lib.mcrrs_launch(rrs,n,None)==0
                        assert lib.mc_forest_law_finish(carrier,n,stage,None)==0
                    driver.call('cuCtxSynchronize')
                    values=[driver.read_checked(p) for p in ptr]
                    for i in (0,1,2,12,15,16):assert values[i]==raw[i],('input mutation',i)
                    result=array('i');result.frombytes(values[17])
                    triplets=array('i');triplets.frombytes(values[5])
                    table=array('i');table.frombytes(values[3])
                    for row in range(n):
                        assert table[row*700+699]==1,'GPU metadata or stale ownership gate failed'
                        count=table[row*700+698]
                        assert 1<=count<=nodes
                        node_counts[count]=node_counts.get(count,0)+1
                        first,second,selected,nchild=result[row*4:row*4+4]
                        assert 0<=first<16 and 0<=second<16,(first,second)
                        assert -1<=selected<count
                        counts[first*16+second]+=1;root_accepts+=selected>=0
                        root_children[nchild]=root_children.get(nchild,0)+1
                        tokens=triplets[row*48:row*48+16];parents=triplets[row*48+16:row*48+32]
                        depth=[0]*16
                        for j in range(1,count):
                            assert 0<=parents[j]<j
                            depth[j]=depth[parents[j]]+1
                        depths[max(depth)]=depths.get(max(depth),0)+1
                        for parent in range(count):
                            children=[tokens[j] for j in range(1,count) if parents[j]==parent]
                            assert len(children)==len(set(children)),'replacement in siblings'
                        assert all(parent==-1 for parent in parents[count:])
                    while len(driver.allocations)>begin:
                        p,_,_=driver.allocations.pop();driver.call('cuMemFree_v2',p)
                z=[abs(n-args.trials*p)/math.sqrt(args.trials*p*(1-p)) for n,p in zip(counts,expected)]
                result={'verification_nodes':nodes,'proposal_shape':topology,
                        'completed_sequences':args.trials,'observed_counts':counts,
                        'expected_probabilities':expected,'max_cell_standard_deviations':max(z),
                        'gate':7,'root_acceptance':root_accepts/args.trials,
                        'root_child_counts':root_children,'maximum_depth_counts':depths,
                        'actual_node_counts':node_counts}
                report['checks'].append(result)
                assert max(z)<7,result
        report['passed']=True
    except BaseException as exc:
        report['error']=str(exc);raise
    finally:
        if driver:driver.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'completed_sequences':args.trials*8,
                      'max_sigma':max(x['max_cell_standard_deviations'] for x in report['checks'])}))


if __name__=='__main__':main()
