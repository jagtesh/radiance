#!/usr/bin/env python3
"""Independent accept-first oracle and balanced old/new GPU verifier timings.

Run under the GPU experiment lock. RNG is Radiance's request-bound FP64 uniform,
not upstream's unrecovered stateful mt19937_64 stream.
"""
import argparse
from array import array
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'ptx-port'))
from driver_probe import Driver


def uniform(seed,pos,key):
    mask=(1<<64)-1
    z=((seed^key)*0x9e3779b97f4a7c15+pos+0x9e3779b97f4a7c15)&mask
    z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask
    z=((z^(z>>27))*0x94d049bb133111eb)&mask
    return ((z^(z>>31))>>11)*2**-53


def fixture(rows,n,kind):
    ids=[];values=[];params=bytearray();states=bytearray();expected=[];branches=[]
    sparse=kind.endswith('_sparse');kind=kind.removesuffix('_sparse')
    for row in range(rows):
        seed=100+row;pos=37+row;x=row%16
        qi=list(range(16));q=[1/16]*16;status=1;flags=0;state_seed=seed;state_pos=pos
        target=list(range(n));logits=[0.0]*n;eligible=True
        if kind=='accept':logits=[0.0 if i==x else -math.inf for i in target]
        elif kind=='reject':target=[i+32 for i in target]
        elif kind=='duplicates':target=[i//2 for i in target]
        elif kind=='holes':
            target=[i if i%3 else -1 for i in target]
            logits=[-math.inf if i%5 else -1.25 for i in range(n)]
        elif kind=='nonuniform':
            # Exact stored FP32 Q, not host-double ideal probabilities.
            q=[struct.unpack('<f',struct.pack('<f',(i+1)/136))[0] for i in range(16)]
            logits=[struct.unpack('<f',struct.pack('<f',-i/17))[0] for i in range(n)]
        elif kind=='onehot':qi=[x];q=[1.0]
        elif kind=='stale_seed':state_seed+=1;eligible=False
        elif kind=='stale_pos':state_pos+=1;eligible=False
        elif kind=='greedy':flags=1;eligible=False
        elif kind=='bad_status':status=-1;eligible=False
        elif kind=='bad_q':q[0]=.5;eligible=False
        elif kind=='nan':logits[0]=math.nan;eligible=False
        elif kind=='infinity':logits[0]=math.inf;eligible=False
        elif kind=='empty':logits=[-math.inf]*n;eligible=False
        elif kind!='mixed':raise ValueError(kind)
        if sparse:
            for j in range(20,n):target[j]=-1;logits[j]=-math.inf
        p=bytearray(96);struct.pack_into('<QQ',p,0,seed,pos);struct.pack_into('<I',p,88,flags)
        s=bytearray(184);struct.pack_into('<QQQiI',s,0,state_seed,0,77,0,1)
        struct.pack_into('<Q4i',s,32,state_pos,status,1,x,len(q))
        struct.pack_into('<16i',s,56,*(qi+[-1]*(16-len(q))))
        struct.pack_into('<16f',s,120,*(q+[0]*(16-len(q))))
        result=2047;branch='ordinary'
        if eligible:
            top=max(v for i,v in zip(target,logits) if i>=0)
            weights=[math.exp(v-top) if i>=0 and v!=-math.inf else 0.0 for i,v in zip(target,logits)]
            total=sum(weights);prob=[w/total for w in weights]
            px=sum(w for i,w in zip(target,weights) if i==x)/total
            qx=q[qi.index(x)]
            if px>uniform(seed,pos,0x41435054)*qx:result=x;branch='accept'
            else:
                branch='residual';mass=prob.copy()
                for token,qvalue in zip(qi,q):
                    positions=[j for j,i in enumerate(target) if i==token and weights[j]>0]
                    if positions:
                        amount=max(0.0,sum(weights[j] for j in positions)/total-qvalue)
                        for j in positions:mass[j]=0.0
                        mass[positions[0]]=amount
                total_mass=sum(mass)
                if total_mass<=0:mass=weights;total_mass=total;branch='fallback'
                cut=uniform(seed,pos,0x52534944)*total_mass
                for i,m in zip(target,mass):
                    if m>0:
                        result=i;cut-=m
                        if cut<=0:break
        ids.extend(target);values.extend(logits);params+=p;states+=s;expected.append(result);branches.append(branch)
    inputs=[array('i',ids).tobytes(),array('f',values).tobytes(),bytes(params),bytes(states)]
    return inputs,array('i',[2047]*rows).tobytes(),expected,branches


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--plugin',type=Path,help='Explicit candidate plugin; reference remains the existing spechub')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    build=Path(__file__).resolve().parents[3]/'build/mcproto-integration'
    paths=[args.plugin.resolve() if args.plugin else build/'mcproto_full.so',build/'radiance_home/kernels/spechub.so']
    report={'passed':False,'checks':[],'timings':[],
            'scope':'Same filtered target plane and Radiance uniforms; not whole MC host/RRS parity',
            'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                      paths+[Path(__file__),build/'adapter-mc.so',build/'adapter-verify-reference.so']}}
    adapters=[];d=None
    try:
        d=Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'),hip_mode=True);report['device']=d.name
        for path,adapter_name in zip(paths,('adapter-mc.so','adapter-verify-reference.so')):
            a=c.CDLL(str(build/adapter_name));a.radbench_load.argtypes=[c.c_char_p];a.radbench_load.restype=c.c_int
            a.radbench_error.restype=c.c_char_p;a.radbench_verify_name.restype=c.c_char_p
            a.radbench_verify.argtypes=[c.POINTER(c.c_uint64),c.c_int,c.c_int,c.c_int,c.c_void_p]
            a.radbench_verify.restype=c.c_int
            if a.radbench_load(str(path).encode()):raise RuntimeError(a.radbench_error().decode())
            adapters.append(a)
        report['routes']=[a.radbench_verify_name().decode() for a in adapters]
        assert report['routes']==['mcproto_dflash_verify_observed','spechub_dflash_couple_verify']

        def prepare(rows,n,kind):
            inputs,out,expected,branches=fixture(rows,n,kind)
            inp=[d.allocate(v) for v in inputs];outputs=[d.allocate(out) for _ in adapters]
            pointers=[(c.c_uint64*5)(*[p.value for p in inp],o.value) for o in outputs]
            def launch(route,stream):
                rc=adapters[route].radbench_verify(pointers[route],rows,n,2048,stream)
                if rc:raise RuntimeError(f'verifier launch returned {rc}')
            def check():
                for i,p in enumerate(inp):assert d.read_checked(p)==inputs[i],'input mutation'
                for o in outputs:
                    actual=array('i');actual.frombytes(d.read_checked(o))
                    assert list(actual)==expected,(kind,n,list(actual),expected)
            return launch,check,{b:branches.count(b) for b in set(branches)}

        for n in (64,1024):
            for kind in ('accept','reject','mixed','accept_sparse','reject_sparse','mixed_sparse','duplicates','holes','nonuniform','onehot',
                         'stale_seed','stale_pos','greedy','bad_status','bad_q','nan','infinity','empty'):
                launch,check,branches=prepare(32,n,kind)
                for route in (0,1):launch(route,None)
                d.call('cuCtxSynchronize');check()
                report['checks'].append({'n':n,'kind':kind,'rows':32,'branches':branches,'passed':True})
        for n in (64,1024):
            for kind in ('accept','mixed','reject','accept_sparse','mixed_sparse','reject_sparse'):
                launch,check,branches=prepare(1,n,kind);windows={0:[],1:[]}
                for route in (0,1,1,0):
                    windows[route].append(d.benchmark(lambda stream:launch(route,stream),nodes=64,repeats=4,batches=7))
                check()
                result={'M':1,'n':n,'kind':kind,'branches':branches,
                        'median_us':{report['routes'][i]:statistics.median(w['median_us'] for w in wins) for i,wins in windows.items()},
                        'windows':windows}
                report['timings'].append(result);print(json.dumps(result),flush=True)
        report['passed']=True
    except BaseException as error:
        report['error']=repr(error);raise
    finally:
        if d is not None:d.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
