#!/usr/bin/env python3
"""Independent block-law GPU checks on Radiance planes; run under the GPU lock."""
import argparse
from array import array
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'ptx-port'))
from driver_probe import Driver
from verifier_probe import uniform


def f32(value):
    return struct.unpack('<f',struct.pack('<f',value))[0]


def reference(planes,qs,path,seed,pos):
    # Same valid-domain block law as the independently compiled reconstruction
    # compared to original CPU bytes. Inputs here are the final Radiance planes.
    p=[]
    for row in planes:
        top=max(v for _,v in row)
        weights=[math.exp(v-top) for _,v in row];total=sum(weights)
        values=[w/total for w in weights];total2=sum(values)
        p.append([(token,v/total2) for (token,_),v in zip(row,values)])
    a=[1.0]+[0.0]*len(path);selected=0
    for i in range(1,len(path)+1):
        px=dict(p[i-1]).get(path[i-1],0.0);q=qs[i-1][path[i-1]]
        a[i]=min(1.0,a[i-1]*px/q)
        if not a[i]>0:break
        rho=a[i]
        if i<len(path):
            mass=sum(max(0.0,a[i]*v-qs[i].get(t,0.0)) for t,v in p[i])
            denominator=(mass+1.0)-a[i]
            rho=mass/denominator if denominator>0 else 0.0
        if rho>uniform(seed,pos+i-1,0x41435054):selected=i
    mass=[v if selected==len(path) else max(0.0,a[selected]*v-qs[selected].get(t,0.0))
          for t,v in p[selected]]
    total=sum(mass)
    if not total>0:mass=[v for _,v in p[selected]];total=sum(mass)
    cut=uniform(seed,pos+selected,0x52534944)*total;bonus=-1
    for (token,_),value in zip(p[selected],mass):
        if value>0:
            bonus=token;cut-=value
            if cut<=0:break
    return selected,path[:selected]+[bonus]


def row_reference(plane,q,x,seed,pos):
    top=max(v for _,v in plane);weights=[math.exp(v-top) for _,v in plane]
    total=sum(weights)
    px=sum(w for (token,_),w in zip(plane,weights) if token==x)/total
    if px>uniform(seed,pos,0x41435054)*q[x]:return x
    target={}
    for (token,_),w in zip(plane,weights):target[token]=target.get(token,0.0)+w
    seen=set();residual=[]
    for (token,_),w in zip(plane,weights):
        if token in q:
            amount=max(0.0,target[token]/total-q[token]) if token not in seen else 0.0
            seen.add(token)
        else:amount=w/total
        residual.append(amount)
    mass=sum(residual)
    if not mass>0:residual=weights;mass=total
    cut=uniform(seed,pos,0x52534944)*mass;last=-1
    for (token,_),value in zip(plane,residual):
        if value>0:
            last=token;cut-=value
            if cut<=0:break
    return last


def fixture(sequences,steps,n,kind):
    gen=random.Random(20261030+steps+n)
    ids=[];val=[];params=bytearray();states=bytearray();expect_tokens=[];expect_accept=[]
    for seq in range(sequences):
        seed=100+seq;pos=37+seq*16
        path=[gen.randrange(16) for _ in range(steps)]
        qs=[]
        for _ in range(steps):
            q=[gen.randrange(1,31) if kind=='nonuniform' else 1 for _ in range(16)]
            total=sum(q);qs.append({i:f32(v/total) for i,v in enumerate(q)})
        planes=[]
        for i in range(steps+1):
            active=129 if kind=='wide' else 20
            tokens=[j+32 if kind=='disjoint' else j for j in range(active)]
            values=[f32(-j/17) if kind=='nonuniform' else 0.0 for j in range(active)]
            if kind=='accept' and i<steps:values=[0.0 if t==path[i] else -math.inf for t in tokens]
            if kind=='duplicate':tokens[1]=tokens[0]
            planes.append([(t,v) for t,v in zip(tokens,values) if math.isfinite(v)])
            ids.extend(tokens+[-1]*(n-active));val.extend(values+[-math.inf]*(n-active))
            p=bytearray(96);struct.pack_into('<QQ',p,0,seed,pos+i)
            if kind=='greedy':struct.pack_into('<I',p,88,1)
            params+=p
            s=bytearray(184)
            if i<steps:
                struct.pack_into('<QQQiI',s,0,seed+(1 if kind=='stale' else 0),0,seq+1,0,1)
                struct.pack_into('<Q4i',s,32,pos+i,1,i+1,path[i],16)
                struct.pack_into('<16i',s,56,*range(16));struct.pack_into('<16f',s,120,*qs[i].values())
                if kind=='mc_status':struct.pack_into('<i',s,40,2)
                if kind=='partial' and i==1:struct.pack_into('<i',s,40,0)
            states+=s
        tokens=[2047]*(steps+1);counts=[-1]*(steps+1)
        if kind not in ('wide','duplicate','stale','greedy'):
            length=min(steps,1) if kind=='partial' else steps
            counts[0],emitted=reference(planes[:length+1],qs[:length],path[:length],seed,pos)
            counts[1:length+1]=[-2]*length
            tokens[:len(emitted)]=emitted
            if kind=='partial':
                for i in range(length+1,steps):tokens[i]=row_reference(planes[i],qs[i],path[i],seed,pos+i)
        elif kind in ('wide','duplicate'):
            for i in range(steps):tokens[i]=row_reference(planes[i],qs[i],path[i],seed,pos+i)
        expect_tokens+=tokens;expect_accept+=counts
    raw=[array('i',ids).tobytes(),array('f',val).tobytes(),bytes(params),bytes(states),
         array('i',[2047]*len(expect_tokens)).tobytes(),array('i',[-773]*len(expect_accept)).tobytes()]
    return raw,expect_tokens,expect_accept


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--plugin',type=Path,help='Explicit candidate plugin')
    parser.add_argument('--adapter',type=Path,help='Adapter compiled against the candidate ABI')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    build=Path(__file__).resolve().parents[3]/'build/mcproto-integration'
    plugin=args.plugin.resolve() if args.plugin else build/'mcblock.so';adapter=args.adapter.resolve() if args.adapter else build/'adapter-block.so'
    report={'passed':False,'checks':[],'scope':'Block recurrence on filtered Radiance planes and coordinate RNG; no host seed/filter parity',
            'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                      (plugin,adapter,Path(__file__),Path(__file__).with_name('block_verify.hip'))}}
    d=None
    try:
        a=c.CDLL(str(adapter));a.radbench_load.argtypes=[c.c_char_p];a.radbench_load.restype=c.c_int
        a.radbench_block_name.restype=c.c_char_p;a.radbench_error.restype=c.c_char_p
        a.radbench_block_verify.argtypes=[c.POINTER(c.c_uint64),c.c_int,c.c_int,c.c_int,c.c_void_p]
        a.radbench_block_verify.restype=c.c_int
        if a.radbench_load(str(plugin).encode()):raise RuntimeError(a.radbench_error().decode())
        assert a.radbench_block_name() in (b'mc_block_verify_observed',b'dflash_block_verify')
        report['kernel']=a.radbench_block_name().decode()
        d=Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'),hip_mode=True);report['device']=d.name
        for steps in (1,3,7,8):
            for n in (64,1024):
                for kind in ('mixed','accept','disjoint','nonuniform','mc_status','partial','duplicate','stale','greedy','wide'):
                    if kind=='wide' and n<129:continue
                    raw,expected_tokens,expected_accept=fixture(32,steps,n,kind)
                    inp=[d.allocate(v) for v in raw]
                    ptr=(c.c_uint64*6)(*[v.value for v in inp]);rows=32*(steps+1)
                    rc=a.radbench_block_verify(ptr,rows,n,2048,None)
                    if rc:raise RuntimeError(f'block launch returned {rc}')
                    d.call('cuCtxSynchronize')
                    for i in range(4):assert d.read_checked(inp[i])==raw[i],'input mutation'
                    for output,expected in zip(inp[4:],(expected_tokens,expected_accept)):
                        actual=array('i');actual.frombytes(d.read_checked(output))
                        assert list(actual)==expected,(steps,n,kind,list(actual),expected)
                    report['checks'].append({'steps':steps,'n':n,'kind':kind,'sequences':32,'passed':True})
                    d.close();d=Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'),hip_mode=True)
        report['passed']=True
    finally:
        if d:d.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'cases':len(report['checks']),'sequences':32*len(report['checks'])}))


if __name__=='__main__':main()
