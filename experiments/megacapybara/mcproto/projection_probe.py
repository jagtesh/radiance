#!/usr/bin/env python3
"""Serialized real-row WMMA check: BF16 weights, FP32 vs BF16 output epilogue."""
import argparse
from array import array
import ctypes as c
import hashlib
import json
from pathlib import Path
import statistics
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'ptx-port'))
from driver_probe import Driver


def bf16_bits(value):
    bits=struct.unpack('<I',struct.pack('<f',value))[0]
    return (bits+0x7fff+((bits>>16)&1))>>16


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plugin',type=Path,required=True)
    ap.add_argument('--adapter',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    report={'passed':False,'cases':[],'plugin_sha256':sha(args.plugin),
            'adapter_sha256':sha(args.adapter),'source_sha256':sha(Path(__file__)),
            'scope':'cache-warm projection kernel only, not serving throughput'}
    d=None
    try:
        d=Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'),hip_mode=True)
        report['device']=d.name
        adapter=c.CDLL(str(args.adapter.resolve()))
        adapter.radbench_load.argtypes=[c.c_char_p];adapter.radbench_load.restype=c.c_int
        adapter.radbench_error.restype=c.c_char_p
        adapter.radbench_project.argtypes=[c.POINTER(c.c_uint64),c.c_int,c.c_int,c.c_int,c.c_int,c.c_void_p]
        adapter.radbench_project.restype=c.c_int
        if adapter.radbench_load(str(args.plugin.resolve()).encode()):
            raise RuntimeError(adapter.radbench_error().decode())
        for rows in (1,7,21):
            columns,width=256,5120
            xi=[[((j*7+r*11)%29)-14 for j in range(width)] for r in range(rows)]
            wi=[[((j*3+n*5)%31)-15 for j in range(width)] for n in range(columns)]
            # All products/sums are exact dyadics, independent of WMMA reduction order.
            expected=[sum(a*b for a,b in zip(x,w))/1024 for x in xi for w in wi]
            x=array('H',(bf16_bits(v/32) for row in xi for v in row)).tobytes()
            w=array('H',(bf16_bits(v/32) for row in wi for v in row)).tobytes()
            inputs=[d.allocate(x),d.allocate(w)]
            outputs=[d.allocate(bytes(rows*columns*2)),d.allocate(bytes(rows*columns*4))]
            pointers=[(c.c_uint64*3)(inputs[0].value,inputs[1].value,o.value) for o in outputs]
            def launch(fp32,stream):
                rc=adapter.radbench_project(pointers[fp32],rows,columns,width,fp32,stream)
                if rc:raise RuntimeError(f'projection launch returned {rc}')
            for fp32 in (0,1):launch(fp32,None)
            d.call('cuCtxSynchronize')
            actual=array('f');actual.frombytes(d.read_checked(outputs[1]))
            rounded=array('H');rounded.frombytes(d.read_checked(outputs[0]))
            assert list(actual)==expected,'FP32 output is not the unrounded accumulator'
            assert list(rounded)==[bf16_bits(v) for v in expected],'BF16 baseline mismatch'
            lost=sum(v!=struct.unpack('<f',struct.pack('<I',b<<16))[0] for v,b in zip(actual,rounded))
            assert lost>0,'fixture failed to expose BF16 precision loss'
            windows={0:[],1:[]}
            for fp32 in (0,1,1,0,1,0,0,1):
                windows[fp32].append(d.benchmark(lambda stream:launch(fp32,stream)))
            assert d.read_checked(inputs[0])==x and d.read_checked(inputs[1])==w,'input changed'
            for output in outputs:d.read_checked(output)
            case={'M':rows,'N':columns,'K':width,'weights':'unchanged BF16',
                  'fp32_exact_cpu_oracle':True,'bf16_rounding_oracle':True,
                  'outputs_preserving_additional_bits':lost,'guards_and_inputs_passed':True,
                  'windows':{str(k):v for k,v in windows.items()},
                  'median_us':{'fp32_output' if k else 'bf16_output':statistics.median(t['median_us'] for t in v)
                               for k,v in windows.items()}}
            report['cases'].append(case)
            print(json.dumps(case),flush=True)
        assert sha(args.plugin)==report['plugin_sha256'],'plugin changed during run'
        report['passed']=True
    except BaseException as error:
        report['error']=repr(error)
        raise
    finally:
        if d is not None:d.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
