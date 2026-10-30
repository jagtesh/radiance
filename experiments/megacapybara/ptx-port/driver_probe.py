#!/usr/bin/env python3
"""Bounded CUDA-driver API probe of ZLUDA; run under the GPU experiment lock."""
import argparse
from array import array
import ctypes as c
import hashlib
import json
import math
import statistics
from pathlib import Path
import struct
import time

from isolate import SYMBOL

SMOKE = b'''.version 6.0
.target sm_52
.address_size 64
.visible .entry smoke(.param .u64 output) {
 .reg .b64 %rd<2>;
 .reg .b32 %r<4>;
 ld.param.u64 %rd0, [output];
 mov.u32 %r0, %tid.x;
 mul.wide.u32 %rd1, %r0, 4;
 add.u64 %rd1, %rd1, %rd0;
 add.u32 %r1, %r0, 17;
 st.global.u32 [%rd1], %r1;
 ret;
}
'''


class Driver:
    def __init__(self, path, hip_mode=False):
        self.lib = c.CDLL(str(path))
        self.allocations, self.modules = [], []
        self.context = c.c_void_p()
        signatures = {
            'cuInit': [c.c_uint], 'cuDeviceGet': [c.POINTER(c.c_int), c.c_int],
            'cuDeviceGetName': [c.c_char_p, c.c_int, c.c_int],
            'cuCtxCreate_v2': [c.POINTER(c.c_void_p), c.c_uint, c.c_int],
            'cuCtxDestroy_v2': [c.c_void_p], 'cuCtxSynchronize': [],
            'cuModuleLoadData': [c.POINTER(c.c_void_p), c.c_void_p],
            'cuModuleUnload': [c.c_void_p],
            'cuModuleGetFunction': [c.POINTER(c.c_void_p), c.c_void_p, c.c_char_p],
            'cuMemAlloc_v2': [c.POINTER(c.c_uint64), c.c_size_t],
            'cuMemFree_v2': [c.c_uint64],
            'cuMemcpyHtoD_v2': [c.c_uint64, c.c_void_p, c.c_size_t],
            'cuMemcpyDtoH_v2': [c.c_void_p, c.c_uint64, c.c_size_t],
            'cuLaunchKernel': [c.c_void_p] + [c.c_uint]*7 + [c.c_void_p, c.POINTER(c.c_void_p), c.POINTER(c.c_void_p)],
            'cuStreamCreate': [c.POINTER(c.c_void_p), c.c_uint],
            'cuStreamDestroy_v2': [c.c_void_p],
            'cuStreamBeginCapture_v2': [c.c_void_p, c.c_int],
            'cuStreamEndCapture': [c.c_void_p, c.POINTER(c.c_void_p)],
            'cuGraphInstantiateWithFlags': [c.POINTER(c.c_void_p), c.c_void_p, c.c_uint64],
            'cuGraphLaunch': [c.c_void_p, c.c_void_p],
            'cuGraphExecDestroy': [c.c_void_p], 'cuGraphDestroy': [c.c_void_p],
            'cuEventCreate': [c.POINTER(c.c_void_p), c.c_uint],
            'cuEventRecord': [c.c_void_p, c.c_void_p],
            'cuEventSynchronize': [c.c_void_p],
            'cuEventElapsedTime': [c.POINTER(c.c_float), c.c_void_p, c.c_void_p],
            'cuEventDestroy_v2': [c.c_void_p],
        }
        # On Linux x86-64 these enumerated HIP driver entry points have the same
        # register/argument ABI as our declared CUDA calls. Device pointer bits
        # are carried in uint64_t storage, not dereferenced on the host.
        hip_names = {
            'cuInit':'hipInit','cuDeviceGet':'hipDeviceGet','cuDeviceGetName':'hipDeviceGetName',
            'cuCtxCreate_v2':'hipCtxCreate','cuCtxDestroy_v2':'hipCtxDestroy',
            'cuCtxSynchronize':'hipDeviceSynchronize','cuModuleLoadData':'hipModuleLoadData',
            'cuModuleUnload':'hipModuleUnload','cuModuleGetFunction':'hipModuleGetFunction',
            'cuMemAlloc_v2':'hipMalloc','cuMemFree_v2':'hipFree',
            'cuMemcpyHtoD_v2':'hipMemcpyHtoD','cuMemcpyDtoH_v2':'hipMemcpyDtoH',
            'cuLaunchKernel':'hipModuleLaunchKernel','cuStreamCreate':'hipStreamCreateWithFlags',
            'cuStreamDestroy_v2':'hipStreamDestroy','cuStreamBeginCapture_v2':'hipStreamBeginCapture',
            'cuStreamEndCapture':'hipStreamEndCapture','cuGraphInstantiateWithFlags':'hipGraphInstantiateWithFlags',
            'cuGraphLaunch':'hipGraphLaunch','cuGraphExecDestroy':'hipGraphExecDestroy',
            'cuGraphDestroy':'hipGraphDestroy','cuEventCreate':'hipEventCreateWithFlags',
            'cuEventRecord':'hipEventRecord','cuEventSynchronize':'hipEventSynchronize',
            'cuEventElapsedTime':'hipEventElapsedTime','cuEventDestroy_v2':'hipEventDestroy',
        }
        assert c.sizeof(c.c_void_p) == 8
        self.api = {}
        for name, sig in signatures.items():
            f = getattr(self.lib, hip_names[name] if hip_mode else name)
            f.argtypes, f.restype = sig, c.c_int
            self.api[name] = f
        self.call('cuInit', 0)
        dev = c.c_int()
        self.call('cuDeviceGet', c.byref(dev), 0)
        name = c.create_string_buffer(256)
        self.call('cuDeviceGetName', name, len(name), dev)
        self.name = name.value.decode()
        self.call('cuCtxCreate_v2', c.byref(self.context), 0, dev)

    def call(self, name, *args):
        rc = self.api[name](*args)
        if rc: raise RuntimeError(f'{name} returned CUDA error {rc}')

    def module(self, ptx, symbol):
        module, function = c.c_void_p(), c.c_void_p()
        data = c.create_string_buffer(ptx)
        start = time.perf_counter()
        self.call('cuModuleLoadData', c.byref(module), data)
        elapsed = time.perf_counter() - start
        self.modules.append(module)
        self.call('cuModuleGetFunction', c.byref(function), module, symbol.encode())
        return function, elapsed

    def allocate(self, data):
        # 256-byte guards preserve alignment while detecting adjacent writes.
        guarded = b'\xa5'*256 + data + b'\xa5'*256
        ptr = c.c_uint64()
        self.call('cuMemAlloc_v2', c.byref(ptr), len(guarded))
        self.allocations.append((ptr.value, len(data), bytes(data)))
        host = c.create_string_buffer(guarded)
        self.call('cuMemcpyHtoD_v2', ptr, host, len(guarded))
        return c.c_uint64(ptr.value + 256)

    def read_checked(self, ptr):
        base = ptr.value - 256
        _, n, _ = next(row for row in self.allocations if row[0] == base)
        host = c.create_string_buffer(n + 512)
        self.call('cuMemcpyDtoH_v2', host, base, n + 512)
        raw = host.raw
        if raw[:256] != b'\xa5'*256 or raw[-256:] != b'\xa5'*256:
            raise AssertionError('device allocation guard overwritten')
        return raw[256:-256]

    def launch(self, function, pointers, grid, block=256, stream=None):
        args = (c.c_void_p * len(pointers))(*(c.addressof(p) for p in pointers))
        self.call('cuLaunchKernel', function, *grid, block, 1, 1, 0, stream, args, None)

    def benchmark(self, launch, nodes=128, repeats=8, batches=11):
        """Graph device-event timing avoids Python launch gaps; cache-warm microbench only."""
        stream, graph, executable, start, end = (c.c_void_p() for _ in range(5))
        try:
            self.call('cuStreamCreate', c.byref(stream), 1)
            self.call('cuEventCreate', c.byref(start), 0)
            self.call('cuEventCreate', c.byref(end), 0)
            self.call('cuStreamBeginCapture_v2', stream, 0)
            for _ in range(nodes): launch(stream)
            self.call('cuStreamEndCapture', stream, c.byref(graph))
            self.call('cuGraphInstantiateWithFlags', c.byref(executable), graph, 0)
            warmup_start = time.monotonic()
            while time.monotonic()-warmup_start < 0.3:
                for _ in range(10): self.call('cuGraphLaunch', executable, stream)
                self.call('cuCtxSynchronize')
            samples = []
            for _ in range(batches):
                self.call('cuEventRecord', start, stream)
                for _ in range(repeats): self.call('cuGraphLaunch', executable, stream)
                self.call('cuEventRecord', end, stream)
                self.call('cuEventSynchronize', end)
                milliseconds = c.c_float()
                self.call('cuEventElapsedTime', c.byref(milliseconds), start, end)
                samples.append(milliseconds.value*1000/(nodes*repeats))
            return {'median_us': statistics.median(samples), 'samples_us': samples,
                    'graph_nodes': nodes, 'graph_replays_per_sample': repeats,
                    'timing': 'device events, graph replay, same buffers, cache-warm'}
        finally:
            if executable.value: self.call('cuGraphExecDestroy', executable)
            if graph.value: self.call('cuGraphDestroy', graph)
            if start.value: self.call('cuEventDestroy_v2', start)
            if end.value: self.call('cuEventDestroy_v2', end)
            if stream.value: self.call('cuStreamDestroy_v2', stream)

    def close(self):
        for ptr, _, _ in reversed(self.allocations): self.call('cuMemFree_v2', ptr)
        self.allocations.clear()
        for module in reversed(self.modules): self.call('cuModuleUnload', module)
        self.modules.clear()
        if self.context.value:
            self.call('cuCtxDestroy_v2', self.context)
            self.context = c.c_void_p()


def f32(x): return struct.unpack('<f', struct.pack('<f', x))[0]


def fixture(sequences, seed, mode):
    """Bounded synthetic token tables; all indexing contracts come from PTX."""
    import random
    rng = random.Random(seed)
    rows = 257
    def values(n):
        if mode == 'zero': return array('f', [0.0]*n)
        if mode == 'signed': return array('f', (rng.uniform(-2, 2) for _ in range(n)))
        return array('f', ((rng.randrange(-8, 9)/8) for _ in range(n)))
    base = values(sequences*112)
    ids = array('i', (token for _ in range(sequences*7) for token in rng.sample(range(rows),16)))
    # Unique candidates make observed token IDs identify the sampled index too.
    for start, slot, token in [(0,0,0),(len(ids)-16,15,rows-1)]:
        row = ids[start:start+16]
        if token in row:
            other = row.index(token)
            row[other],row[slot] = row[slot],row[other]
        else: row[slot] = token
        ids[start:start+16] = row
    features = values(sequences*2048)
    def bf16(n):
        vals = values(n)
        # Truncate to bf16; CPU reference consumes these exact bits.
        return array('H', (struct.unpack('<I', struct.pack('<f', v))[0] >> 16 for v in vals))
    predecessor, candidate = bf16(rows*256), bf16(rows*256)
    mapping = array('i', reversed(range(rows)))
    anchors = array('i', (rng.randrange(rows) for _ in range(sequences)))
    sentinel = f32(1234567.0)
    output = array('f', [sentinel]*(sequences*1792))
    return [base, ids, features, predecessor, candidate, mapping, anchors, output]


def reference(buffers, exact=False):
    """Independent FP64 dot, or scalar FP32 FMA + 32-lane XOR tree oracle."""
    base, ids, features, pred, cand, mapping, anchors, out = buffers
    result = array('f', out)
    expand = lambda bits: struct.unpack('<f', struct.pack('<I', bits << 16))[0]
    fma = c.CDLL('libm.so.6').fmaf
    fma.argtypes, fma.restype = [c.c_float]*3, c.c_float
    for seq in range(len(anchors)):
        for x in range(7):
            for y in range(16):
                if x == 0 and y != 0: continue
                row = anchors[seq] if x == 0 else mapping[ids[seq*112 + (x-1)*16+y]]
                products = [f32(features[seq*2048+(x+1)*256+j]*expand(pred[row*256+j])) for j in range(256)]
                for k in range(16):
                    token = ids[seq*112+x*16+k]
                    if exact:
                        lanes = [0.0]*32
                        for lane in range(32):
                            for j in range(lane, 256, 32):
                                lanes[lane] = fma(products[j], expand(cand[token*256+j]), lanes[lane])
                        for mask in (16, 8, 4, 2, 1):
                            lanes = [f32(lanes[lane]+lanes[lane ^ mask]) for lane in range(32)]
                        dot = lanes[0]
                    else:
                        dot = math.fsum(products[j]*expand(cand[token*256+j]) for j in range(256))
                    result[seq*1792+x*256+y*16+k] = f32(dot+base[seq*112+x*16+k])
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--zluda', required=True, type=Path)
    ap.add_argument('--ptx', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--hip', type=Path, help='Optional manual HIP reconstruction shared library')
    ap.add_argument('--benchmark', action='store_true')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    report = {'passed': False, 'stage': 'initialization', 'cases': [],
              'zluda_sha256': hashlib.sha256(a.zluda.read_bytes()).hexdigest(),
              'ptx_sha256': hashlib.sha256(a.ptx.read_bytes()).hexdigest()}
    d = None
    try:
        d = Driver(a.zluda)
        report['device'] = d.name
        report['stage'] = 'smoke_compile'
        fn, seconds = d.module(SMOKE, 'smoke')
        report['smoke_compile_s'] = seconds
        ptr = d.allocate(bytes(32*4))
        report['stage'] = 'smoke_launch'
        d.launch(fn, [ptr], (1, 1, 1), 32)
        d.call('cuCtxSynchronize')
        actual = struct.unpack('<32I', d.read_checked(ptr))
        assert actual == tuple(range(17, 49)), actual
        report['smoke_passed'] = True
        report['stage'] = 'selector_compile'
        fn, seconds = d.module(a.ptx.read_bytes(), SYMBOL)
        report['selector_compile_s'] = seconds
        report['stage'] = 'selector_launch'
        hip = None
        if a.hip:
            hip = c.CDLL(str(a.hip.resolve()))
            hip.mc_pairs_launch.argtypes = [c.POINTER(c.c_uint64), c.c_uint, c.c_void_p]
            hip.mc_pairs_launch.restype = c.c_int
            report['hip_sha256'] = hashlib.sha256(a.hip.read_bytes()).hexdigest()
        for sequences, seed, mode in [(1, 1, 'zero'), (1, 2, 'signed'), (3, 3, 'dyadic')]:
            buffers = fixture(sequences, seed, mode)
            expected = reference(buffers)
            exact = reference(buffers, exact=True)
            pointers = [d.allocate(b.tobytes()) for b in buffers]
            d.launch(fn, pointers, (7, 16, sequences))
            d.call('cuCtxSynchronize')
            raw = [d.read_checked(p) for p in pointers]
            for original, actual in zip(buffers[:-1], raw[:-1]):
                assert original.tobytes() == actual, 'input changed'
            actual = array('f'); actual.frombytes(raw[-1])
            errors = [abs(x-y) for x, y in zip(actual, expected)]
            assert all(math.isfinite(x) for x in actual), 'non-finite output'
            assert all(e <= 3e-4 + 3e-5*abs(y) for e, y in zip(errors, expected)), max(errors)
            # Skipped x=0/y>0 entries must remain bit-identical canaries.
            for seq in range(sequences):
                assert actual[seq*1792+16:seq*1792+256] == buffers[-1][seq*1792+16:seq*1792+256]
            assert actual.tobytes() == exact.tobytes(), 'PTX/FP32 instruction-order oracle mismatch'
            case = {'sequences': sequences, 'seed': seed, 'mode': mode,
                    'max_abs_fp64_dot_error': max(errors), 'guards_and_inputs_unchanged': True,
                    'bit_exact_fp32_oracle': True}
            if hip:
                raw_pointers = (c.c_uint64*8)(*(p.value for p in pointers))
                def hip_launch(stream):
                    rc = hip.mc_pairs_launch(raw_pointers, sequences, stream)
                    if rc: raise RuntimeError(f'HIP launch returned {rc}')
                # Reset output so skipped rows are checked independently for HIP too.
                original = c.create_string_buffer(buffers[-1].tobytes())
                d.call('cuMemcpyHtoD_v2', pointers[-1], original, len(buffers[-1])*4)
                hip_launch(None)
                d.call('cuCtxSynchronize')
                assert d.read_checked(pointers[-1]) == exact.tobytes(), 'HIP/FP32 oracle mismatch'
                for original, pointer in zip(buffers[:-1], pointers[:-1]):
                    assert d.read_checked(pointer) == original.tobytes(), 'HIP input changed'
                case['hip_bit_exact_fp32_oracle'] = True
            if a.benchmark and mode != 'zero':
                case['zluda_latency'] = d.benchmark(lambda stream: d.launch(fn, pointers, (7,16,sequences), stream=stream))
                if hip: case['hip_latency'] = d.benchmark(hip_launch)
            report['cases'].append(case)
        report['stage'], report['passed'] = 'complete', True
    except BaseException as error:
        report['error'] = repr(error)
        raise
    finally:
        if d is not None:
            try: d.close()
            except Exception as error: report['cleanup_error'] = repr(error)
        (a.out / 'receipt.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__': main()
