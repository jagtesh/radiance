#!/usr/bin/env python3
"""Selected-tail KV commit versus full-path reference, including in-place overlap.

Checks FP8/BF16 bytes, prefix preservation, rejected-sibling visibility bounds,
selected-path truncations, and untouched guard regions. Not scheduler coverage.
"""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import numpy as np
from tree_attn_probe import Driver, i32, pack_cache
from tree_gdn_probe import path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plugin',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    files=[args.plugin,Path(__file__),Path(__file__).with_name('tree_attn_probe.hip')]
    report={'passed':False,'scope':__doc__,'checks':[],
            'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    driver=None
    try:
        driver=Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'),hip_mode=True)
        report['device']=driver.name
        lib=c.CDLL(str(args.plugin.resolve()))
        lib.mc_tree_kv_commit_compact.argtypes=[c.POINTER(c.c_uint64)]+[c.c_int]*5+[c.c_void_p]
        def invoke(raw,geometry,inplace):
            begin=len(driver.allocations)
            try:
                ptr=[driver.allocate(v) for v in raw]
                addresses=[p.value for p in ptr]
                if inplace:addresses[6]=addresses[0]
                carrier=(c.c_uint64*11)(*addresses)
                assert lib.mc_tree_kv_commit_compact(carrier,*geometry,None)==0
                driver.call('cuCtxSynchronize')
                values=[driver.read_checked(p) for p in ptr]
                for i in range(11):
                    if i not in ((0,8,9,10) if inplace else (6,8,9,10)):
                        assert values[i]==raw[i],('input mutation',i)
                if inplace:values[6]=values[0]
                return values
            finally:
                while len(driver.allocations)>begin:
                    p,_,_=driver.allocations.pop();driver.call('cuMemFree_v2',p)
        for nodes in (8,16):
            topologies=[[-1]+list(range(nodes-1)),[-1]+list(range(nodes-2))+[nodes-3],
                        [-1]+[(i-1)//2 for i in range(1,nodes)]]
            for topology,parents0 in enumerate(topologies):
                for fp8 in (0,1):
                    N,H=3,4;prefix=[15,16,257];parents=[parents0]*N
                    maxb=(max(prefix)+nodes+15)//16+1;nblocks=N*maxb+3
                    rng=np.random.default_rng(123+nodes*31+topology*7+fp8)
                    bt=rng.permutation(nblocks)[:N*maxb].astype('<i4').reshape(N,maxb)
                    dest_bt=np.roll(bt,1,axis=1).copy()
                    # Byte-preserving storage: values are arbitrary finite codes.
                    dtype='u1' if fp8 else '<u2';row_bytes=512 if fp8 else 1024
                    records=[rng.integers(0,64,size=(p+nodes,H,512),dtype=dtype) for p in prefix]
                    cache=pack_cache(records,bt,nblocks,H,fp8)
                    ctx=[p+nodes for p in prefix];cu=list(range(0,(N+1)*nodes,nodes))
                    commits=0
                    for seq in range(N):
                        for leaf in range(-1,nodes):
                            picks=[-1]*N;picks[seq]=leaf
                            selected=[records[s][:prefix[s]].copy() for s in range(N)]
                            ancestry=path(parents0,leaf)
                            selected[seq]=np.concatenate([selected[seq],records[seq][np.array(ancestry,dtype=int)+prefix[seq]]])
                            expected_ctx=i32([len(r) for r in selected])
                            for inplace in (False,True):
                                if inplace:
                                    destination=cache;target_bt=bt
                                    expected_records=[r.copy() for r in records]
                                    for s in range(N):expected_records[s][:len(selected[s])]=selected[s]
                                    expected=pack_cache(expected_records,bt,nblocks,H,fp8)
                                else:
                                    target_bt=dest_bt
                                    destination=pack_cache([records[s][:prefix[s]] for s in range(N)],
                                                          dest_bt,nblocks,H,fp8,fill=0x91 if fp8 else 0x9191)
                                    expected=pack_cache(selected,dest_bt,nblocks,H,fp8,fill=0x91 if fp8 else 0x9191)
                                raw=[cache,bt.tobytes(),i32(ctx),i32(cu),i32([p for row in parents for p in row]),
                                     i32(picks),destination,target_bt.tobytes(),i32([-991]*N),
                                     b'\x91'*(N*H*16*row_bytes),i32([-991]*N)]
                                values=invoke(raw,(N,H,maxb,nblocks,fp8),inplace)
                                assert values[6]==expected,('KV bytes',nodes,topology,fp8,seq,leaf,inplace)
                                assert values[8]==expected_ctx,('visibility bound',seq,leaf)
                                commits+=1
                    # Refuse bad selected/parent metadata before mutating a cache.
                    invalid_checks=0
                    for bad_kind in ('selected','parent','page'):
                        raw=[cache,bt.tobytes(),i32(ctx),i32(cu),i32([p for row in parents for p in row]),
                             i32([nodes-1]*N),cache,bt.tobytes(),i32([-991]*N),
                             b'\x91'*(N*H*16*row_bytes),i32([-991]*N)]
                        if bad_kind=='selected':raw[5]=i32([nodes]*N)
                        if bad_kind=='parent':
                            bad=[p for row in parents for p in row]
                            for s in range(N):bad[s*nodes+nodes-1]=nodes-1
                            raw[4]=i32(bad)
                        if bad_kind=='page':raw[1]=i32([-1]*(N*maxb))
                        values=invoke(raw,(N,H,maxb,nblocks,fp8),True)
                        assert values[6]==cache and values[8]==raw[8]
                        assert values[10]==i32([-1]*N)
                        invalid_checks+=1
                    report['checks'].append({'nodes':nodes,'topology':topology,'fp8':bool(fp8),
                        'commits':commits,'invalid_checks':invalid_checks,'inplace_and_separate':True,
                        'prefix_untouched':True,'all_bytes_exact':True,'guards_checked':True})
        report['passed']=True
    except BaseException as exc:
        report['error']=str(exc);raise
    finally:
        if driver:driver.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'fixtures':len(report['checks']),
                      'commits':sum(x['commits'] for x in report['checks']),
                      'invalid_checks':sum(x['invalid_checks'] for x in report['checks'])}))


if __name__=='__main__':main()
