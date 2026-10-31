#!/usr/bin/env python3
"""Compare isolated AMD RRS directly with unchanged original CPU RRS instructions."""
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


def f32(x):
    return struct.unpack('<f',struct.pack('<f',x))[0]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    root=Path(__file__).resolve().parents[3]
    parser.add_argument('--oracle',type=Path,default=root/'build/megacapybara-host-oracle/20261030-host-rrs-original-bridge/host_rrs_oracle.so')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    plugin=root/'build/mcproto-integration/mcrrs-probe.so'
    report={'passed':False,'batches':[],
        'scope':'Ordered target/Q/children and explicit random words; not engine forest/KV or request RNG routing',
        'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                  (Path(__file__),Path(__file__).with_suffix('.hip'),plugin,args.oracle)}}
    original=c.CDLL(str(args.oracle));original.mc_original_rrs.argtypes=[
        c.POINTER(c.c_float),c.POINTER(c.c_int),c.c_int,c.POINTER(c.c_int),c.c_int,
        c.POINTER(c.c_double),c.POINTER(c.c_int),c.c_int,c.POINTER(c.c_uint64),c.c_int,c.c_int,
        c.POINTER(c.c_int),c.POINTER(c.c_int),c.POINTER(c.c_int),c.POINTER(c.c_double)]
    original.mc_original_rrs.restype=c.c_int
    gpu=c.CDLL(str(plugin));gpu.mcrrs_launch.argtypes=[c.POINTER(c.c_uint64),c.c_int,c.c_void_p]
    gpu.mcrrs_launch.restype=c.c_int
    gen=random.Random(20261030);d=None;counts={'forced':0,'child':0,'bonus':0};max_error=0
    try:
        d=Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'),hip_mode=True);report['device']=d.name
        for batch in range(32):
            planes=[[] for _ in range(7)];expected=[];expected_p=[]
            for row in range(256):
                case=batch*256+row;n=(1,4,16,64,128)[case%5];nq=min(n,16)
                kind=(case//5)%6
                ids=[i+(32 if kind==1 else 0) for i in range(n)]
                logits=sorted([f32(-gen.randrange(1000)/79) for _ in range(n)],reverse=True)
                if kind==0:logits=[0.0]*n
                if kind==2:logits=[0.0]+[-math.inf]*(n-1)
                qi=list(range(nq));q=[gen.randrange(1,100) if kind==3 else 1 for _ in qi]
                total=sum(q);q=[v/total for v in q]
                if kind==4:q=[1.0]+[0.0]*(nq-1)
                children=qi.copy();gen.shuffle(children);children=children[:(case//30)%(min(nq,8)+1)]
                forced=ids[case%n] if (case//270)%3==0 else -1
                words=[gen.getrandbits(64) for _ in range(18)]
                if case%50==0:words=[0]*18
                if case%50==1:words=[(1<<64)-1]*18
                if case%50==2:words=[1<<63]*18
                lg=(c.c_float*n)(*logits);ti=(c.c_int*n)(*ids)
                ch=(c.c_int*len(children))(*children);qq=(c.c_double*nq)(*q);qids=(c.c_int*nq)(*qi)
                ww=(c.c_uint64*18)(*words);index=c.c_int(-99);bonus=c.c_int(-991);used=c.c_int(-99)
                remaining=(c.c_double*n)(*([-773.0]*n))
                inputs=(lg,ti,ch,qq,qids,ww);before=[bytes(v) for v in inputs]
                rc=original.mc_original_rrs(lg,ti,n,ch,len(children),qq,qids,nq,ww,18,forced,
                    c.byref(index),c.byref(bonus),c.byref(used),remaining)
                assert rc==0,(case,rc)
                assert [bytes(v) for v in inputs]==before,'original input mutation'
                expected += [index.value,bonus.value,used.value]
                expected_p += list(remaining)+[-773.0]*(128-n)
                counts['forced' if index.value==-2 else 'bonus' if index.value==-1 else 'child']+=1
                planes[0]+=logits+[0.0]*(128-n);planes[1]+=ids+[-1]*(128-n)
                planes[2]+=q+[0.0]*(16-nq);planes[3]+=qi+[-1]*(16-nq)
                planes[4]+=children+[-1]*(16-len(children));planes[5]+=[n,nq,len(children),forced]
                planes[6]+=words
            raw=[array(kind,values).tobytes() for kind,values in zip(('f','i','d','i','i','i','Q'),planes)]
            raw += [array('i',[-99]*(256*3)).tobytes(),array('d',[-773.0]*(256*128)).tobytes()]
            allocations=[d.allocate(v) for v in raw];ptr=(c.c_uint64*9)(*[v.value for v in allocations])
            assert gpu.mcrrs_launch(ptr,256,None)==0
            d.call('cuCtxSynchronize')
            for i in range(7):assert d.read_checked(allocations[i])==raw[i],'GPU input mutation'
            actual=array('i');actual.frombytes(d.read_checked(allocations[7]))
            assert list(actual)==expected,(batch,list(actual),expected)
            actual_p=array('d');actual_p.frombytes(d.read_checked(allocations[8]))
            for got,want in zip(actual_p,expected_p):
                error=abs(got-want);max_error=max(max_error,error)
                assert math.isfinite(got) and error<=2e-13,(batch,got,want)
            report['batches'].append({'batch':batch,'rows':256,'passed':True})
        report['passed']=True;report['outcomes']=counts;report['max_probability_abs_error']=max_error
    finally:
        if d:d.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'original_vs_gpu_cases':32*256,'outcomes':counts,
                      'max_probability_abs_error':max_error}))


if __name__=='__main__':main()
