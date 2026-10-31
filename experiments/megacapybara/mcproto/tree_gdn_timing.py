#!/usr/bin/env python3
"""Cycling-state GPU-event timing of full-state versus compact tree forward+commit.

Component-only: no target weights, attention, drafter, sampler or serving loop.
"""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
from tree_gdn_probe import Probe, fixture, gather, ints, SHEAD


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build-dir',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    tree=args.build_dir.resolve()/'mctree-gdn-probe.so'
    stock=args.build_dir.resolve()/'mctree-gdn-stock.so'
    report={'passed':False,'scope':__doc__,'checks':[],
            'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (tree,stock,Path(__file__))}}
    probe=Probe(tree,stock,True);d=probe.d
    report['device']=d.name
    try:
        for parents in ([-1,0,1,2,3,4,5,5],[-1,0,1,2,3,4,5,0],[-1,0,0,1,1,2,2,3]):
            for compact in (False,True):
                start=len(d.allocations);calls=[];H,Hg=48,16;D=(2*Hg+H)*128
                for cycle in range(32):
                    raw,_=fixture([parents],H,Hg,100+cycle)
                    if compact:
                        raw[9]=gather(raw[9],[8],H*SHEAD*4);raw[19]=ints([0])
                        raw.append(bytes(8*H*648*4))
                    ptr=[d.allocate(v) for v in raw]
                    picks=d.allocate(ints([7]));state=d.allocate(bytes(H*SHEAD*4));conv=d.allocate(bytes(D*3*2))
                    fwd=(c.c_uint64*len(ptr))(*(p.value for p in ptr))
                    commit=[ptr[i].value for i in (9,10,19,0,3,12,18)]+[picks.value,state.value,conv.value]
                    if compact:commit.append(ptr[21].value)
                    calls.append((fwd,(c.c_uint64*len(commit))(*commit)))
                cycle=0
                def launch(stream):
                    nonlocal cycle
                    forward,commit=calls[cycle%len(calls)];cycle+=1
                    assert probe.tree.mc_tree_gdn_launch(forward,1,H,Hg,2 if compact else 1,stream)==0
                    fn=probe.tree.mc_tree_gdn_compact_commit if compact else probe.tree.mc_tree_gdn_commit
                    assert fn(commit,1,H,Hg,stream)==0
                timing=d.benchmark(launch,nodes=64,repeats=4,batches=9)
                timing['timing']='device events; graph replay; 32 independent cycling state sets; weights absent'
                report['checks'].append({'parents':parents,'compact':compact,'cycling_layers':32,
                    'allocated_payload_bytes':sum(n for _,n,_ in d.allocations[start:]),'timing':timing})
                while len(d.allocations)>start:
                    p,_,_=d.allocations.pop();d.call('cuMemFree_v2',p)
        report['passed']=True
    finally:
        d.close();(args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['checks'],indent=2))


if __name__=='__main__':main()
