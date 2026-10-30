#!/usr/bin/env python3
"""Launch translated AMD code objects with HIP alone: no CUDA/ZLUDA library."""
import argparse
from array import array
import hashlib
import json
from pathlib import Path

from driver_probe import Driver, fixture, reference
from isolate import SYMBOL,WALK_SYMBOL
from walk_probe import check_case


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--hip-runtime',required=True,type=Path)
    ap.add_argument('--pairs',required=True,type=Path)
    ap.add_argument('--walk',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    report = {'passed':False,'cases':[], 'stage':'initialization',
              'code_objects':{name:hashlib.sha256(path.read_bytes()).hexdigest()
                              for name,path in [('pairs',a.pairs),('walk',a.walk)]}}
    d = None
    try:
        d = Driver(a.hip_runtime,hip_mode=True)
        report['device'] = d.name
        report['stage'] = 'load_and_check_pairs'
        fn,seconds = d.module(a.pairs.read_bytes(),SYMBOL)
        report['pairs_module_load_s'] = seconds
        for sequences,seed,mode in [(1,11,'signed'),(3,12,'dyadic')]:
            buffers = fixture(sequences,seed,mode)
            expected = reference(buffers,exact=True)
            pointers = [d.allocate(b.tobytes()) for b in buffers]
            d.launch(fn,pointers,(7,16,sequences))
            d.call('cuCtxSynchronize')
            for original,pointer in zip(buffers[:-1],pointers[:-1]):
                assert d.read_checked(pointer) == original.tobytes(),'input changed'
            assert d.read_checked(pointers[-1]) == expected.tobytes(),'exact FP32 oracle mismatch'
            latency = d.benchmark(lambda stream:d.launch(fn,pointers,(7,16,sequences),stream=stream))
            report['cases'].append({'kernel':'pairs','sequences':sequences,'seed':seed,
                                    'mode':mode,'bit_exact_fp32_oracle':True,'latency':latency})
        report['stage'] = 'load_and_check_walk'
        fn,seconds = d.module(a.walk.read_bytes(),WALK_SYMBOL)
        report['walk_module_load_s'] = seconds
        for spec in [(1,11,'signed',0,1,False,True,True),
                     (1,12,'signed',1,1,False,True,True),
                     (3,13,'dyadic',0.7,0.95,False,True,False),
                     (3,14,'signed',1.3,0.5,False,False,False),
                     (1,15,'signed',1,1,True,True,False),
                     (512,16,'zero',1,0.5,False,False,False)]:
            case = check_case(d,fn,*spec)
            case['kernel'] = 'walk'
            report['cases'].append(case)
        report['stage'] = 'check_loaded_libraries'
        maps = Path('/proc/self/maps').read_text()
        report['cuda_or_zluda_library_loaded'] = any(name in maps for name in ['libcuda.so','libnvcuda.so','libzluda'])
        assert not report['cuda_or_zluda_library_loaded'],'unexpected CUDA/ZLUDA shim loaded'
        report['passed'],report['stage'] = True,'complete'
    except BaseException as error:
        report['error'] = repr(error)
        raise
    finally:
        if d is not None:
            try: d.close()
            except Exception as error: report['cleanup_error'] = repr(error)
        (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)


if __name__ == '__main__': main()
