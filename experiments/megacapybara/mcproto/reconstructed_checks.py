#!/usr/bin/env python3
"""Original PTX vs shared reconstructed HIP and its Radiance nucleus/state adapter."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'ptx-port'))
from driver_probe import Driver
from isolate import SYMBOL,WALK_SYMBOL
from radiance_compare import make_case
from walk_probe import check_case


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[3];build=root/'build/mcproto-integration'
    original=root/'experiments/megacapybara/results/20261030-ptx-translation/amd-code'
    report={'passed':False,'standalone':[],'integrated':[]}
    d=None
    try:
        d=Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'),hip_mode=True)
        walk,_=d.module((original/'003-walk.hsaco').read_bytes(),WALK_SYMBOL)
        pairs,_=d.module((original/'002-pairs.hsaco').read_bytes(),SYMBOL)
        hip=c.CDLL(str(build/'selector_walk-reconstructed.so'))
        hip.mc_walk_launch.argtypes=[c.POINTER(c.c_uint64),c.c_uint,c.c_void_p]
        hip.mc_walk_launch.restype=c.c_int
        for spec in [(3,3,'dyadic',.7,.95,False,True,False),
                     (3,4,'signed',1.3,.5,False,False,False),
                     (1,6,'signed',1,1,True,True,False),
                     (512,7,'zero',1,1,False,False,False),
                     (512,8,'zero',1,.5,False,False,False),
                     (512,9,'zero',1,.05,False,False,False)]:
            report['standalone'].append(check_case(d,walk,*spec,hip=hip))
        adapter=c.CDLL(str(build/'adapter-mc.so'))
        adapter.radbench_load.argtypes=[c.c_char_p];adapter.radbench_load.restype=c.c_int
        adapter.radbench_error.restype=c.c_char_p
        adapter.radbench_launch.argtypes=[c.POINTER(c.c_uint64),c.c_int,c.c_void_p]
        adapter.radbench_launch.restype=c.c_int
        if adapter.radbench_load(str(build/'mcselector.so').encode()):raise RuntimeError(adapter.radbench_error().decode())
        for n,seed,temp,p in [(1,11,.7,.95),(3,12,1.3,.5),(3,13,1,.05)]:
            _,case,guards=make_case(d,adapter,walk,pairs,n,seed,True,True,hip_walk=hip,
                                    sample_temperature=temp,sample_top_p=p)
            guards();case['guards_passed']=True;report['integrated'].append(case)
        report['artifact_sha256']={name:hashlib.sha256((build/name).read_bytes()).hexdigest()
                                  for name in ('mcselector.so','selector_walk-reconstructed.so','adapter-mc.so')}
        report['passed']=True
    except BaseException as error:
        report['error']=repr(error);raise
    finally:
        if d is not None:d.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)


if __name__=='__main__':main()
