#!/usr/bin/env python3
"""Execute original translated support PTX through HIP and compare editable AMD ports."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from driver_probe import Driver

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / 'build/mcproto-integration'
TRANSLATION = ROOT / 'experiments/megacapybara/results/20261030-ptx-forest-translation/receipt.json'


def i32(values): return np.asarray(values, dtype='<i4').tobytes()
def f32(values): return np.asarray(values, dtype='<f4').tobytes()
def bf16(values):
    x = np.asarray(values, dtype='<f4').view('<u4')
    return ((x + 0x7fff + ((x >> 16) & 1)) >> 16).astype('<u2')
def bf_float(values): return (values.astype('<u4') << 16).view('<f4')


class Probe:
    def __init__(self, translation, native):
        self.entries = json.loads(translation.read_text())['entries']
        self.d = Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'), hip_mode=True)
        self.native = c.CDLL(str(native))
        self.native.mc_support_launch.argtypes = [c.c_int, c.POINTER(c.c_uint64), c.c_int, c.c_int, c.c_void_p]
        self.native.mc_support_launch.restype = c.c_int
        self.functions = {}
        self.checks = []

    def check(self, kind, module, needle, N, width, raw, expected, grid, block=256, extra=None):
        entry, = [e for e in self.entries if e['module'] == module and needle in e['signature']]
        assert entry['translation'] == 'loaded', entry['symbol']
        if entry['symbol'] not in self.functions:
            obj, = entry['amd_objects']; binary = Path(obj['file']).read_bytes()
            assert hashlib.sha256(binary).hexdigest() == obj['sha256']
            fn, _ = self.d.module(binary, entry['symbol']); self.functions[entry['symbol']] = fn
        fn = self.functions[entry['symbol']]
        first = len(self.d.allocations)
        try:
            params = [c.c_uint64(0) if v is None else c.c_int(v) if isinstance(v, int) else self.d.allocate(v) for v in raw]
            self.d.launch(fn, params, grid, block=block); self.d.call('cuCtxSynchronize')
            for j, value in enumerate(raw):
                if isinstance(value, bytes):
                    got = self.d.read_checked(params[j]); want = expected.get(j, value)
                    assert got == want, ('translated original', module, needle, N, width, j, extra,
                        sum(a != b for a, b in zip(got, want)))
            for j in expected:
                data = c.create_string_buffer(raw[j])
                self.d.call('cuMemcpyHtoD_v2', params[j], data, len(raw[j]))
            ptrs = (c.c_uint64 * len(params))(*(p.value for p in params))
            rc = self.native.mc_support_launch(kind, ptrs, N, width, None)
            assert rc == 0, ('native launch', rc)
            self.d.call('cuCtxSynchronize')
            for j, value in enumerate(raw):
                if isinstance(value, bytes):
                    got = self.d.read_checked(params[j]); want = expected.get(j, value)
                    assert got == want, ('editable HIP', module, needle, N, width, j, extra,
                        sum(a != b for a, b in zip(got, want)))
            self.checks.append({'kind': kind, 'module': module, 'signature': entry['signature'],
                'sequences_or_rows': N, 'width': width, 'fixture': extra,
                'original_ptx_vs_cpu_exact': True, 'native_hip_vs_original_exact': True,
                'guards_and_immutable_inputs': True})
        finally:
            while len(self.d.allocations) > first:
                pointer, _, _ = self.d.allocations.pop(); self.d.call('cuMemFree_v2', pointer)


def fixture_suite(probe):
    rng = np.random.default_rng(20261030)
    dyadic = lambda shape: rng.integers(-32, 33, size=shape).astype('<f4') / 16
    for module, H in (('ptx-005.ptx', 2048), ('ptx-006.ptx', 2560), ('ptx-010.ptx', 5120)):
        for N in (1, 3, 15):
            emb = bf16(dyadic((23, H))); mask = dyadic(H); anchors = rng.integers(0, 23, size=N)
            out = np.tile(mask, (N * 8 + 2, 1)); out[-2:] = 991
            out[np.arange(N) * 8] = bf_float(emb[anchors])
            probe.check(0, module, 'embed_block_kernel(', N, H,
                [emb.tobytes(), i32(anchors), mask.tobytes(), f32(np.full(out.shape, 991))],
                {3: out.tobytes()}, (H // (8 * 64), N * 8, 1), block=64)
        if module == 'ptx-010.ptx':
            for N in (1, 3):
                x, scale, weight, output = dyadic((N * 8, H)), dyadic((N * 8, 4, H // 16)), dyadic((4, H)), dyadic((N * 8, H))
                result = (weight[2] + np.repeat(scale[:, 2], 16, axis=1)) * x
                for row in range(N * 8):
                    if row % 8:
                        result[row] = ((weight[3].astype(np.float64) + np.repeat(scale[row, 3], 16)) * x[row - 1] + result[row]).astype('<f4')
                result += output
                probe.check(1, module, 'conv_finish_kernel(', N, H,
                    [x.tobytes(), scale.tobytes(), weight.tobytes(), output.tobytes()], {3: result.tobytes()}, (H // 256, N * 8, 1))
    for H in (2048, 5120):
        for N in (1, 3, 15):
            for counts_present in (False, True):
                src = dyadic((N, 8, H)); counts = rng.integers(1, 9, size=N)
                result = src[np.arange(N), counts - 1 if counts_present else np.zeros(N, dtype=int)]
                probe.check(2, 'ptx-011.ptx', f'gather_rows_kernel<{H}>', N, H,
                    [src.tobytes(), 8, i32(counts) if counts_present else None, f32(np.full((N, H), 991))],
                    {3: result.tobytes()}, (N, 1, 1), extra={'counts_present': counts_present})
            for steps in (1, 3, 8):
                src = dyadic((19, 8, H)); tokens = rng.integers(0, 248320, size=(19, 8), dtype='<i4')
                table = np.full((3, 15), -987, dtype='<i4')
                table[0, :N] = rng.choice(19, size=N, replace=False)
                table[1, :N] = rng.integers(1, 9, size=N)
                table[2, :N] = rng.integers(0, 248320, size=N)
                rows = np.stack([src[table[0, s], min(t, table[1, s] - 1)] for s in range(N) for t in range(steps)])
                output_tokens = [tokens[table[0, s], t] if t < table[1, s] - 1 else table[2, s] for s in range(N) for t in range(steps)]
                probe.check(3, 'ptx-011.ptx', f'gather_catch_up_kernel<{H}>', N, H,
                    [src.tobytes(), tokens.tobytes(), table.tobytes(), steps, f32(np.full(rows.shape, 991)), i32([-991] * (N * steps))],
                    {4: rows.tobytes(), 5: i32(output_tokens)}, (N * steps, 1, 1), extra={'steps': steps})
    for T in (0, 1, 2, 3, 4, 7, 16, 33):
        for start in (0, 1, 3, 17):
            for module, width, stride in (('ptx-004.ptx', 8192, 12288), ('ptx-012.ptx', 10240, 16384)):
                src = dyadic((T, stride)); state = dyadic((width, 4)); result = state.copy()
                for t in range(max(0, T - 4), T): result[:, (start + t) % 4] = src[t, :width]
                probe.check(4, module, 'ring_kernel(', 1, width,
                    [src.tobytes(), state.tobytes(), i32([start]), T], {1: result.tobytes()}, (width // 256, 1, 1), extra={'T': T, 'position': start})
        src = dyadic((T, 10240)); state = dyadic((3, 10240))
        result = np.concatenate([state, src])[-3:]
        probe.check(5, 'ptx-003.ptx', 'conv_state_kernel(', 1, 10240,
            [src.tobytes(), state.tobytes(), T], {1: result.tobytes()}, (40, 1, 1), extra={'T': T})
    # Independent E4M3 nearest-even oracle, including its finite maximum and signed zero.
    levels = np.asarray([(i & 7) / 512 if i < 8 else (1 + (i & 7) / 8) * 2.**((i >> 3) - 7) for i in range(127)])
    for N, H in ((1, 32), (1, 5120), (3, 2048)):
        for family in ('zero', 'dyadic', 'random', 'scale_boundary'):
            src = dyadic((N, H)) if family == 'dyadic' else rng.normal(size=(N, H)).astype('<f4')
            if family == 'zero': src[:] = 0; src.flat[::2] = -0.
            if family == 'scale_boundary':
                src = src.reshape(-1, 32); powers = np.arange(len(src)) % 181 - 90
                src[:] = np.ldexp(np.where(np.arange(32) % 2, -.875, .875), powers[:, None])
                src[::3, 0] = np.nextafter(src[::3, 0], np.float32(np.inf), dtype=np.float32)
                src = src.reshape(N, H)
            grouped = src.reshape(-1, 32); largest = np.max(np.abs(grouped), axis=1)
            mantissa, exp = np.frexp(largest.astype(np.float64))
            exponent = np.where(largest > 0, np.clip(exp - 9 + (mantissa > .875), -127, 127), 0)
            scaled = (grouped.astype(np.float64) * np.exp2(-exponent[:, None])).astype('<f4')
            magnitude = np.abs(scaled).astype(np.float64)
            upper = np.clip(np.searchsorted(levels, magnitude), 0, 126); lower = np.maximum(0, upper - 1)
            down, up = magnitude - levels[lower], levels[upper] - magnitude
            codes = np.where((down < up) | ((down == up) & ((lower % 2) == 0)), lower, upper).astype('u1')
            codes |= np.signbit(scaled).astype('u1') << 7
            scales = (exponent + 127).astype('u1')
            probe.check(6, 'ptx-007.ptx', 'quantize_mxfp8_kernel(', N, H,
                [src.tobytes(), bytes([0x91]) * src.size, bytes([0x91]) * len(scales), N, H],
                {1: codes.tobytes(), 2: scales.tobytes()}, ((len(scales) + 255) // 256, 1, 1), extra={'family': family})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--translation', type=Path, default=TRANSLATION)
    ap.add_argument('--native', type=Path, default=BUILD / 'mc-forest-support.so')
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=False)
    files = [args.translation, args.native, Path(__file__), Path(__file__).with_name('forest_support.hip')]
    report = {'passed': False, 'scope': 'Bounded support components; direct HIP original PTX vs independent CPU and editable AMD implementations; no complete forest',
              'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, 'checks': []}
    probe = None
    try:
        probe = Probe(args.translation, args.native); report['device'] = probe.d.name
        report['checks'] = probe.checks; fixture_suite(probe)
        mappings = Path('/proc/self/maps').read_text()
        assert not any(lib in mappings for lib in ('libcuda.so', '/zluda/', 'libnvcuda.so'))
        report['cuda_zluda_loaded'] = False; report['passed'] = True
    except BaseException as exc:
        report['error'] = repr(exc); raise
    finally:
        if probe: probe.d.close()
        (args.out / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'passed': True, 'cases': len(report['checks'])}))


if __name__ == '__main__': main()
