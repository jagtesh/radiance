#!/usr/bin/env python3
"""Validate unchanged MC selector_walk PTX against independently recovered law."""
import argparse
from array import array
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import struct

from driver_probe import Driver, f32, fixture, reference
from isolate import WALK_SYMBOL


def uniform(seed, round_):
    mask = (1 << 64)-1
    v = ((seed ^ ((round_*-3335678366873096957) & mask))-7046029254386353131) & mask
    v = ((v ^ (v >> 30))*-4658895280553007687) & mask
    v = ((v ^ (v >> 27))*-7723592293110705685) & mask
    return f32(f32(v >> 40)*2**-24)


def law(scores, temperature, top_p, seed, round_):
    # PTX uses strict '>' argmax, keeping first candidate on ties.
    best = max(range(16), key=lambda k: scores[k])
    if temperature <= 0:
        return best, [float(i == best) for i in range(16)]
    log2e = struct.unpack('<f', bytes.fromhex('3baab83f'))[0]
    weights = [f32(2**f32(f32(f32(x-scores[best])/temperature)*log2e)) for x in scores]
    total = 0.0
    for w in weights: total = f32(total+w)
    if top_p < 1:
        threshold = f32(total*top_p)
        retained, total = set(), 0.0
        for k in sorted(range(16), key=lambda k: (-weights[k], k)):
            retained.add(k)
            total = f32(total+weights[k])
            if total >= threshold: break
        weights = [w if k in retained else 0.0 for k, w in enumerate(weights)]
    cut = f32(total*uniform(seed, round_))
    running, picked = 0.0, 15
    for k, w in enumerate(weights):
        running = f32(running+w)
        if cut < running:
            picked = k
            break
    return picked, [f32(w/total) for w in weights]


def check_case(d, fn, sequences, seed, mode, temperature, top_p, bypass=False,
               optional=True, benchmark=False, hip=None):
    buffers = fixture(sequences, seed, mode)
    base, ids, features, pred, cand, mapping, anchors, _ = buffers
    # Uniform cases need no expensive dot oracle; all input terms are zero.
    edges = None if mode == 'zero' else reference(buffers, exact=True)
    settings = b''.join(struct.pack('<ffQII', temperature, top_p,
                                   (seed+s*0x9e3779b97f4a7c15) & ((1 << 64)-1),
                                   int(bypass), 0xdeadbeef) for s in range(sequences))
    path = array('i', [-1234567]*(sequences*8))
    q = array('f', [1234567.0]*(sequences*112))
    mapped = array('i', [-7654321]*(sequences*112))
    selected_mass = array('f', [1234567.0]*(sequences*7))
    inputs = [base, ids, features, pred, cand, mapping, anchors]
    data = [b.tobytes() for b in inputs]+[settings, path.tobytes(), q.tobytes(), mapped.tobytes()]
    pointers = [d.allocate(raw) for raw in data]
    pointers.append(d.allocate(selected_mass.tobytes()) if optional else c.c_uint64(0))
    d.launch(fn, pointers, (sequences,1,1))
    d.call('cuCtxSynchronize')
    raw = [d.read_checked(p) for p in pointers[:11]]
    if optional: raw.append(d.read_checked(pointers[11]))
    assert raw[:8] == data[:8], 'walk changed input or settings'
    actual_path = array('i'); actual_path.frombytes(raw[8])
    actual_q = array('f'); actual_q.frombytes(raw[9])
    actual_mapped = array('i'); actual_mapped.frombytes(raw[10])
    masses = array('f')
    if optional: masses.frombytes(raw[11])
    expected_mapped = array('i', (mapping[token] for token in ids))
    assert actual_mapped == expected_mapped, 'candidate-id mapping mismatch'
    if bypass:
        assert raw[8] == data[8] and raw[9] == data[9], 'bypass changed path/Q'
        if optional: assert raw[11] == selected_mass.tobytes(), 'bypass changed optional output'
        case = {'sequences': sequences, 'mode': mode, 'bypass': True, 'passed': True}
        if hip:
            compare_hip(d,hip,pointers,data,raw,sequences,optional,case,benchmark)
        return case
    max_q_error = max_mass_error = 0.0
    picked_counts = [0]*16
    for seq in range(sequences):
        previous = 0
        key = (seed+seq*0x9e3779b97f4a7c15) & ((1 << 64)-1)
        for pos in range(7):
            scores = [0.0]*16 if edges is None else edges[seq*1792+pos*256+previous*16:seq*1792+pos*256+previous*16+16]
            picked, probabilities = law(scores, f32(temperature), f32(top_p), key, pos+1)
            token = mapping[ids[seq*112+pos*16+picked]]
            assert actual_path[seq*8+pos] == token, (seq,pos,picked,actual_path[seq*8+pos],token)
            observed = actual_q[seq*112+pos*16:seq*112+pos*16+16]
            assert all(math.isfinite(x) and 0 <= x <= 1 for x in observed), 'invalid Q'
            error = max(abs(x-y) for x,y in zip(observed,probabilities))
            max_q_error = max(max_q_error,error)
            assert error < 3e-6, ('Q mismatch',seq,pos,error)
            assert abs(sum(observed)-1) < 3e-6, 'Q not normalized'
            if optional:
                normal = [math.exp(x-max(scores)) for x in scores]
                expected_mass = normal[picked]/sum(normal)
                error = abs(masses[seq*7+pos]-expected_mass)
                max_mass_error = max(max_mass_error,error)
                assert math.isfinite(masses[seq*7+pos]) and error < 3e-6, 'selected unit-temperature mass mismatch'
            picked_counts[picked] += 1
            previous = picked
        assert actual_path[seq*8+7] == -1234567, '8th path slot changed'
    case = {'sequences': sequences, 'seed': seed, 'mode': mode, 'temperature': temperature,
            'top_p': top_p, 'optional_output': optional, 'passed': True,
            'max_q_error': max_q_error, 'max_unit_temperature_mass_error': max_mass_error,
            'all_paths_match_cpu': True, 'guards_and_inputs_unchanged': True,
            'picked_counts': picked_counts}
    if mode == 'zero' and temperature > 0:
        support = 16 if top_p >= 1 else math.ceil(16*f32(top_p))
        assert all(n == 0 for n in picked_counts[support:]), 'outside nucleus support'
        expected = sequences*7/support
        chi2 = sum((n-expected)**2/expected for n in picked_counts[:support])
        case['uniform_chi2'] = chi2
        # Broad deterministic sanity gate, not a formal randomness certification.
        if sequences >= 512: assert chi2 < 60, 'uniform-law histogram unexpectedly skewed'
    if benchmark:
        case['latency'] = d.benchmark(lambda stream: d.launch(fn,pointers,(sequences,1,1),stream=stream))
    if hip:
        compare_hip(d,hip,pointers,data,raw,sequences,optional,case,benchmark)
    return case


def compare_hip(d,hip,pointers,data,zluda,sequences,optional,case,benchmark):
    for i in range(8,11):
        host = c.create_string_buffer(data[i])
        d.call('cuMemcpyHtoD_v2',pointers[i],host,len(data[i]))
    if optional:
        n = sequences*7*4
        host = c.create_string_buffer(array('f',[1234567.0]*(sequences*7)).tobytes())
        d.call('cuMemcpyHtoD_v2',pointers[11],host,n)
    raw_pointers = (c.c_uint64*12)(*(p.value for p in pointers))
    def launch(stream):
        rc = hip.mc_walk_launch(raw_pointers,sequences,stream)
        if rc: raise RuntimeError(f'HIP walk launch returned {rc}')
    launch(None)
    d.call('cuCtxSynchronize')
    actual = [d.read_checked(p) for p in pointers[:11]]
    if optional: actual.append(d.read_checked(pointers[11]))
    assert actual[:8] == data[:8], 'HIP walk input changed'
    assert actual[8] == zluda[8] and actual[10] == zluda[10], 'HIP walk path or candidate mapping mismatch'
    max_error = 0.0
    for i in ([9,11] if optional else [9]):
        expected = array('f'); expected.frombytes(zluda[i])
        observed = array('f'); observed.frombytes(actual[i])
        error = max(abs(x-y) for x,y in zip(expected,observed))
        assert all(math.isfinite(x) for x in observed) and error < 3e-6, ('HIP float output mismatch',i,error)
        max_error = max(max_error,error)
    case['hip_same_path_and_mapping'] = True
    case['hip_max_float_error_vs_zluda'] = max_error
    if benchmark: case['hip_latency'] = d.benchmark(launch)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--zluda', required=True, type=Path)
    ap.add_argument('--ptx', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--hip', type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    report = {'passed': False, 'cases': [], 'stage': 'initialization',
              'ptx_sha256': hashlib.sha256(a.ptx.read_bytes()).hexdigest(),
              'zluda_sha256': hashlib.sha256(a.zluda.read_bytes()).hexdigest()}
    d = None
    try:
        d = Driver(a.zluda)
        report['device'] = d.name
        report['stage'] = 'compile_walk'
        fn, seconds = d.module(a.ptx.read_bytes(),WALK_SYMBOL)
        report['compile_s'] = seconds
        report['stage'] = 'walk_fixtures'
        hip = None
        if a.hip:
            hip = c.CDLL(str(a.hip.resolve()))
            hip.mc_walk_launch.argtypes = [c.POINTER(c.c_uint64),c.c_uint,c.c_void_p]
            hip.mc_walk_launch.restype = c.c_int
            report['hip_sha256'] = hashlib.sha256(a.hip.read_bytes()).hexdigest()
        specs = [
            (1,1,'signed',0.0,1.0,False,True,True),
            (1,2,'signed',1.0,1.0,False,True,True),
            (3,3,'dyadic',0.7,0.95,False,True,False),
            (3,4,'signed',1.3,0.5,False,False,False),
            (1,5,'zero',0.0,1.0,False,False,False),
            (1,6,'signed',1.0,1.0,True,True,False),
            (512,7,'zero',1.0,1.0,False,False,False),
            (512,8,'zero',1.0,0.5,False,False,False),
            (512,9,'zero',1.0,0.05,False,False,False),
        ]
        for spec in specs:
            report['cases'].append(check_case(d,fn,*spec,hip=hip))
            print(json.dumps(report['cases'][-1]),flush=True)
        report['stage'], report['passed'] = 'complete', True
    except BaseException as error:
        report['error'] = repr(error)
        raise
    finally:
        if d is not None:
            try: d.close()
            except Exception as error: report['cleanup_error'] = repr(error)
        (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({'passed':report['passed'],'stage':report['stage'],'cases':len(report['cases'])}),flush=True)


if __name__ == '__main__': main()
