#!/usr/bin/env python3
"""Isolated FP16-matrix MXF candidate: independent arithmetic error bound.

This preserves the original strict scalar tests separately. Reports changed
rounding explicitly. Passing this gate is not native NVIDIA rounding parity,
whole-kernel validation, inference validation or a performance result.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from driver_probe import Driver
from lower_mxf import TYPES
from lower_mxf_f16 import lower
from mxf_probe import source,values,packed,fragment_c
from lower_mxf import lower as scalar_lower


def fallback_suite(d, out, report):
    """Require the warp-uniform guarded route to reproduce the old scalar body."""
    rng = np.random.default_rng(82713)
    for at in TYPES:
        ptx = source(at, 0, 0, 0, 0, lowerer=lower)
        old = source(at, 0, 0, 0, 0, lowerer=scalar_lower)
        fn, _ = d.module(ptx.encode(), 'tf32_test')
        oracle, _ = d.module(old.encode(), 'tf32_test')
        (out / (at + '-fallback-candidate.ptx')).write_text(ptx)
        (out / (at + '-fallback-scalar.ptx')).write_text(old)
        for W in (1, 8):
            for operand in ('a', 'b'):
                for code in (0, 1, 78, 176, 254, 255):
                    e, m, _ = TYPES[at]
                    a = rng.integers(0, 1 << (e + m + 1), (W, 16, 32), dtype='<u4')
                    b = rng.integers(0, 256, (W, 32, 8), dtype='<u4')
                    if at == 'e4m3': a[(a & 127) == 127] = 0
                    b[(b & 127) == 127] = 0
                    af, bf = packed(a, b, at)
                    cf = fragment_c(rng.normal(size=(W, 16, 8)).astype('<f4'))
                    sa = np.full((W, 32, 4), 127, dtype=np.uint8)
                    sb = sa.copy()
                    # A single selected scale lane in each warp must divert
                    # every lane in that warp, including all normal-scale rows.
                    for w in range(W):
                        (sa if operand == 'a' else sb)[w, (w % 8) * 4, 0] = code
                    data = [af.tobytes(), bf.tobytes(), cf.tobytes(),
                            np.full((W * 32 + 2, 4), 991, dtype='<f4').tobytes(),
                            sa.tobytes(), sb.tobytes()]
                    first = len(d.allocations)
                    try:
                        outputs = []
                        for function in (oracle, fn):
                            p = [d.allocate(v) for v in data]
                            d.launch(function, p, (1, 1, 1), block=W * 32)
                            d.call('cuCtxSynchronize')
                            for i in (0, 1, 2, 4, 5): assert d.read_checked(p[i]) == data[i]
                            got = d.read_checked(p[3])
                            assert got[-32:] == data[3][-32:]
                            outputs.append(got)
                        assert outputs[0] == outputs[1], (at, W, operand, code)
                        report['fallback_checks'].append(dict(format=at, warps=W,
                            operand=operand, scale_code=code, scalar_bit_exact=True,
                            guards_and_immutable_inputs=True))
                    finally:
                        while len(d.allocations) > first:
                            ptr, _, _ = d.allocations.pop()
                            d.call('cuMemFree_v2', ptr)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,checks=[],fallback_checks=[],scope=__doc__,sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('lower_mxf_f16.py'),Path(__file__).with_name('lower_mxf.py'),Path(__file__).with_name('mxf_probe.py'))});d=None
    try:
        d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so'));report['device']=d.name;rng=np.random.default_rng(3173)
        selectors=[(v,t,v,t) for t in range(2) for v in range(4)]+[(0,1,3,2),(3,0,1,3)]
        # Standard FP32 summation bound with34rounding stages covers32products
        # and the subsequent additions/scales. The exact power-of-two scales
        # here keep every nonzero intermediate normal and finite.
        unit=2.**-24;gamma=34*unit/(1-34*unit);report['gamma34']=gamma
        for at in TYPES:
            for ba,ta,bs,tb in selectors:
                text=source(at,ba,ta,bs,tb,lowerer=lower);(args.out/f'{at}-{ba}-{ta}-{bs}-{tb}.ptx').write_text(text);fn,_=d.module(text.encode(),'tf32_test')
                for W in (1,8):
                    e,m,_=TYPES[at];a=rng.integers(0,1<<(e+m+1),(W,16,32),dtype='<u4');b=rng.integers(0,256,(W,32,8),dtype='<u4')
                    if at=='e4m3':a[(a&127)==127]=0
                    b[(b&127)==127]=0
                    sa=rng.integers(123,132,(W,32,4),dtype=np.uint8);sb=rng.integers(123,132,(W,32,4),dtype=np.uint8)
                    ad=values(a,at);bd=values(b,'e4m3');acc=rng.normal(size=(W,16,8)).astype('<f4')
                    for row in range(16):ad[:,row,:]*=(2.**(sa[:,row%8*4+2*ta+row//8,ba].astype(np.int32)-127))[:,None]
                    for col in range(8):bd[:,:,col]*=(2.**(sb[:,col*4+tb,bs].astype(np.int32)-127))[:,None]
                    exact=np.matmul(ad.astype(np.float64),bd.astype(np.float64))+acc.astype(np.float64)
                    magnitude=np.matmul(np.abs(ad.astype(np.float64)),np.abs(bd.astype(np.float64)))+np.abs(acc.astype(np.float64))
                    bound=gamma*magnitude
                    serial=acc.copy()
                    for k in range(32):serial=(ad[:,:,k,None].astype(np.float64)*bd[:,k,None,:].astype(np.float64)+serial).astype('<f4')
                    af,bf=packed(a,b,at);cf=fragment_c(acc);ef=fragment_c(exact);bf_bound=fragment_c(bound);serial_fragment=fragment_c(serial)
                    data=[af.tobytes(),bf.tobytes(),cf.tobytes(),np.full((W*32+2,4),991,dtype='<f4').tobytes(),sa.tobytes(),sb.tobytes()];first=len(d.allocations)
                    try:
                        p=[d.allocate(v) for v in data];d.launch(fn,p,(1,1,1),block=W*32);d.call('cuCtxSynchronize')
                        for i in (0,1,2,4,5):assert d.read_checked(p[i])==data[i]
                        got=np.frombuffer(d.read_checked(p[3]),'<f4').reshape(-1,4);assert np.all(got[-2:]==991)
                        actual=got[:-2].reshape(ef.shape);assert np.all(np.isfinite(actual))
                        difference=np.abs(actual.astype(np.float64)-ef);ratio=float(np.max(difference/bf_bound))
                        assert ratio<=1,(at,ba,ta,bs,tb,W,ratio)
                        report['checks'].append(dict(atype=at,selectors=[ba,ta,bs,tb],warps=W,dense_f64_bound_ratio=ratio,max_absolute_error=float(np.max(difference)),scalar_bit_mismatches=int(np.count_nonzero(actual.view('<u4')!=serial_fragment.view('<u4'))),inputs_immutable_and_guards=True))
                    finally:
                        while len(d.allocations)>first:
                            ptr,_,_=d.allocations.pop();d.call('cuMemFree_v2',ptr)
        fallback_suite(d, args.out, report)
        report['passed']=True
    except BaseException as exc:report['error']=repr(exc);raise
    finally:
        if d:d.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,cases=len(report['checks']),fallback_cases=len(report['fallback_checks']))))


if __name__=='__main__':main()
