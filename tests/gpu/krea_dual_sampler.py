"""Direct HIP gate for the optional Krea Euler/DPM++ 2M step, ABI 39.

Runs tiny hand-computed fixtures against the production plugin, with guarded GPU buffers.
Usage: python3 tests/gpu/krea_dual_sampler.py
"""
import ctypes as c
import fcntl
import json
from pathlib import Path
import struct
from native_abi import Driver, Tensor, Param

class Args(c.Structure):
    _fields_ = [('t', c.POINTER(Tensor)), ('n_t', c.c_int),
                ('p', c.POINTER(Param)), ('n_p', c.c_int),
                ('scratch', c.c_void_p), ('scratch_bytes', c.c_int64),
                ('instance', c.c_void_p), ('rank', c.c_int), ('world_size', c.c_int),
                ('kv_used_max_h', c.c_int32), ('wgp_count', c.c_int32)]

def bf(v):
    u = struct.unpack('<I', struct.pack('<f', v))[0]
    return struct.pack('<H', (u + 0x7fff + ((u >> 16) & 1)) >> 16)

def value(raw):
    return struct.unpack('<f', b'\0\0' + raw)[0]

def check(driver, launch, sampler, step, sn, old, expected, expected_history):
    # All scalar strides are one. Preview/history and state have one lane with one element.
    raw = [bf(2), struct.pack('<f', .5), struct.pack('<f', sn), struct.pack('<f', 1),
           struct.pack('<i', -1), struct.pack('<i', 0), struct.pack('<i', 0),
           struct.pack('<II', 123, 0), struct.pack('<ii', 0, 1), None, None,
           bf(2), bf(old), struct.pack('<f', 1), struct.pack('<i', sampler), struct.pack('<i', step)]
    types = [3, 1, 1, 1, 11, 11, 11, 13, 11, 0, 0, 3, 3, 1, 11, 11]
    tensors = (Tensor * len(raw))()
    ptrs = {}
    try:
        for i, data in enumerate(raw):
            if data is None: continue
            ptrs[i] = driver.allocate(data)
            t = tensors[i]; t.data = ptrs[i].value; t.dtype = types[i]
            dims = [1, 1] if i in (0, 11, 12) else [2 if i in (7, 8) else 1]
            t.rank = len(dims)
            for j, dim in enumerate(dims): t.shape[j] = dim; t.stride[j] = 1
        ps = (Param * 4)()
        for p, (key, val) in zip(ps, [('M', 1), ('n', 1), ('stride', 1), ('dtype', 'bf16')]):
            p.key = key.encode()
            if isinstance(val, str): p.kind = 2; p.sval = val.encode()
            else: p.kind = 1; p.ival = val
        a = Args(tensors, len(raw), ps, len(ps), None, 0, None, 0, 1, -1, 0)
        assert launch(c.byref(a), None) == 0
        driver.call('cuCtxSynchronize')
        for i, ptr in ptrs.items():
            out = driver.read_checked(ptr)
            if i == 11: assert value(out) == expected, (sampler, step, sn, value(out), expected)
            elif i == 12: assert value(out) == expected_history, (value(out), expected_history)
            else: assert out == raw[i], ('mutated read-only tensor', i)
    finally:
        while driver.allocations:
            ptr, _, _ = driver.allocations.pop(); driver.call('cuMemFree_v2', ptr)

if __name__ == '__main__':
    with open('/tmp/radiance-gpu-experiments.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        d = Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'), hip_mode=True)
        try:
            lib = c.CDLL(str(Path('build/radiance_home/kernels/libr4d.so').resolve()))
            assert lib.rad_plugin_abi_version() == 39
            fn = lib.r4d_rad_flow_euler
            fn.argtypes = [c.POINTER(Args), c.c_void_p]; fn.restype = c.c_int
            fixtures = [(2, 0, .25, 200, 1.5, 1), (2, 1, .25, .5, 1.625, 1),
                        (2, 1, 0, 200, 1, 1), (0, 1, .25, 200, 1.5, 200)]
            for fixture in fixtures: check(d, fn, *fixture)
            print(json.dumps({'passed': True, 'device': d.name, 'fixtures': len(fixtures),
                              'checks': ['history reset', 'second-order correction', 'sigma-zero finish',
                                         'Euler unchanged', 'buffer guards', 'read-only tensors']}))
        finally: d.close()
