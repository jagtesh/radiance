#!/usr/bin/env python3
"""Bounded direct-HIP comparisons for newly recovered tree builder and RoPE."""
import argparse
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np
from forest_support_probe import Probe, i32

ROOT = Path(__file__).resolve().parents[3]


def tree_reference(lattice, candidates, budget, anchor, factor, *, sampled=False, seed=0, sample_factor=1.):
    # Independent double-precision probability construction, with stable node/candidate ties.
    def distribution(scores, mass):
        v = scores.astype(np.float64) * factor
        w = np.exp(v - max(v)); return list(mass * w / sum(w))
    frontier = distribution(lattice[0, 0], 1.)
    rows, chosen, parents, masks = [-1], [0], [-1], [1]
    while len(rows) <= budget:
        best = max(range(len(frontier)), key=lambda i: (frontier[i], -i))
        mass = frontier[best]
        if mass <= 0: break
        parent, candidate = divmod(best, 16); frontier[best] = 0
        depth = rows[parent] + 1
        rows.append(depth); chosen.append(candidate); parents.append(parent)
        masks.append(masks[parent] | (1 << (len(rows) - 1)))
        frontier += distribution(lattice[depth + 1, candidate], mass) if depth < 6 else [0.] * 16
    count = len(rows)
    if sampled:
        # Independent scalar transcription of the original integer mixer and
        # FP32 Gumbel score. Admission topology is fixed before this pass.
        mask64 = (1 << 64) - 1
        f32 = lambda x: float(np.float32(x))
        ln2 = struct.unpack('<f', bytes.fromhex('1872313f'))[0]
        for p in range(count):
            if rows[p] > 5:
                continue
            ranks = []
            for c in range(16):
                z = seed ^ (((c + 1) * 0xbf58476d1ce4e5b9) & mask64) ^ ((p * 0x9e3779b97f4a7c15) & mask64)
                z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & mask64
                z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask64
                u = f32(f32(f32(z >> 40) + .5) * 2.**-24)
                inner = f32(f32(math.log2(u)) * -ln2)
                gumbel = math.inf if inner == 0 else f32(f32(math.log2(inner)) * -ln2)
                score = float(lattice[rows[p] + 1, chosen[p], c])
                ranks.append(f32(sample_factor * score + gumbel))
            for j in range(p + 1, count):
                if parents[j] != p:
                    continue
                best = max(range(16), key=lambda c: (ranks[c], -c))
                chosen[j] = best
                ranks[best] = -float.fromhex('0x1.fffffep127')
    tokens = np.full(16, -991, dtype='<i4'); tokens[0] = anchor
    triplets = np.zeros((3, 16), dtype='<i4'); triplets[1] = -1
    triplets[0, 0] = anchor
    for j in range(1, count): tokens[j] = candidates[rows[j], chosen[j]]
    triplets[0, :count] = tokens[:count]
    triplets[1, :count] = parents; triplets[2, :count] = chosen
    return rows, parents, masks, tokens, triplets


def tree_suite(probe):
    rng = np.random.default_rng(381167)
    for module in ('full-006.ptx.xz', 'full-012.ptx.xz'):
        for family in ('flat', 'single_path', 'random'):
            for budget in (0, 1, 2, 7, 15):
                for factor in (0., .5, 1.5):
                    lattice = np.zeros((7, 16, 16), dtype='<f4')
                    if family == 'single_path': lattice[:] = -16; lattice[:, :, 5] = 16
                    if family == 'random': lattice[:] = rng.uniform(-6, 6, lattice.shape)
                    candidates = rng.integers(1, 248320, size=(7, 16), dtype='<i4')
                    table = np.full(900, -777, dtype='<i4'); table[661] = 0
                    table.view('<f4')[665] = factor
                    rows, parents, masks, tokens, triplets = tree_reference(lattice, candidates, budget, 119, factor or 1.)
                    result = table.copy(); result[60] = 1
                    for j in range(16):
                        result[61 + j] = rows[j] + 1 if j < len(rows) else 0
                        result[181 + j] = parents[j] if j < len(rows) else -1
                        result[301 + j] = masks[j] if j < len(rows) else 1 << j
                    initial_tokens = np.full(16, -991, dtype='<i4'); initial_tokens[0] = 119
                    probe.check(7, module, 'build_draft_tree_kernel(', 1, 1,
                        [lattice.tobytes(), candidates.tobytes(), budget, initial_tokens.tobytes(),
                         table.tobytes(), i32([-991] * 48)],
                        {3: tokens.tobytes(), 4: result.tobytes(), 5: triplets.tobytes()}, (1, 1, 1), block=32,
                        extra={'family': family, 'budget': budget, 'score_factor': factor, 'stochastic_reordering': False})


def stochastic_tree_suite(probe):
    rng = np.random.default_rng(764331)
    for module in ('full-006.ptx.xz', 'full-012.ptx.xz'):
        for family in ('flat', 'single_path', 'random'):
            for budget in (0, 1, 2, 7, 15):
                for seed in (0, 0xfedcba9876543210, 0xffffffffffffffff):
                    for sample_factor in (0., .5, 1.5):
                        lattice = np.zeros((7, 16, 16), dtype='<f4')
                        if family == 'single_path':
                            lattice[:] = -16
                            lattice[:, :, 5] = 16
                        if family == 'random':
                            lattice[:] = rng.uniform(-6, 6, lattice.shape)
                        candidates = rng.integers(1, 248320, size=(7, 16), dtype='<i4')
                        table = np.full(900, -777, dtype='<i4')
                        table[661] = 1
                        table.view('<f4')[662] = sample_factor
                        table.view('<u4')[663:665] = [seed & 0xffffffff, seed >> 32]
                        table.view('<f4')[665] = .5
                        rows, parents, masks, tokens, triplets = tree_reference(
                            lattice, candidates, budget, 119, .5,
                            sampled=True, seed=seed, sample_factor=sample_factor)
                        result = table.copy()
                        result[60] = 1
                        for j in range(16):
                            result[61 + j] = rows[j] + 1 if j < len(rows) else 0
                            result[181 + j] = parents[j] if j < len(rows) else -1
                            result[301 + j] = masks[j] if j < len(rows) else 1 << j
                        initial_tokens = np.full(16, -991, dtype='<i4')
                        initial_tokens[0] = 119
                        probe.check(7, module, 'build_draft_tree_kernel(', 1, 1,
                            [lattice.tobytes(), candidates.tobytes(), budget,
                             initial_tokens.tobytes(), table.tobytes(), i32([-991] * 48)],
                            {3: tokens.tobytes(), 4: result.tobytes(), 5: triplets.tobytes()},
                            (1, 1, 1), block=32, extra=dict(family=family, budget=budget,
                                seed=seed, sample_factor=sample_factor, stochastic_reordering=True))


def rope_suite(probe, records):
    rng = np.random.default_rng(30001167)
    for module in ('full-006.ptx.xz', 'full-012.ptx.xz'):
        entry, = [e for e in probe.entries if e['module'] == module and 'rope_table_kernel(' in e['signature']]
        obj, = entry['amd_objects']; binary = Path(obj['file']).read_bytes()
        assert hashlib.sha256(binary).hexdigest() == obj['sha256']
        fn, _ = probe.d.module(binary, entry['symbol'])
        for ragged in (False, True):
            counts = [3, 1, 5] if ragged else [3, 3, 3]; rows = sum(counts)
            sequence = np.repeat(np.arange(3), counts); offsets = np.cumsum([0] + counts)
            table = np.full(900, -777, dtype='<i4'); table[:3] = [0, 65535, 131071]
            table[45:48] = [13, 103, 201]; table[666:670] = offsets; table[682:682 + rows] = sequence
            for explicit in (False, True):
                for use_offset in (False, True):
                    for base, scale in ((10000., 1.), (10000000., 1.), (10000000., 4.)):
                        positions = rng.integers(0, 262144, (rows, 3), dtype='<i4')
                        pos = positions[:, np.arange(32) % 3] if explicit else (
                            table[sequence] + np.arange(rows) - offsets[sequence] +
                            (table[45 + sequence] if use_offset else 0))[:, None]
                        lane = np.arange(32); freq = np.power(base, -2. * lane / 64.)
                        if scale > 1:
                            low = max(0., math.floor(math.log(1303.7972938088067) * 64 / (2 * math.log(base))))
                            high = min(63., math.ceil(math.log(41721.51340188181) * 64 / (2 * math.log(base))))
                            if low == high: high += .001
                            original = 1 - np.clip((lane - low) / (high - low), 0, 1)
                            freq = freq * original + (freq / scale) * (1 - original)
                        angle = pos * freq
                        magnitude = np.float32(1 + .1 * math.log(scale)) if scale > 1 else np.float32(1)
                        expected = np.stack([np.cos(angle).astype('<f4') * magnitude,
                                             np.sin(angle).astype('<f4') * magnitude], axis=-1)
                        first = len(probe.d.allocations)
                        raw = [table.tobytes(), positions.tobytes() if explicit else None, rows,
                               0 if ragged else 3, c.c_uint64(use_offset), c.c_float(base), c.c_float(scale),
                               np.full((rows + 2, 32, 2), 991, dtype='<f4').tobytes()]
                        try:
                            params = [v if isinstance(v, c._SimpleCData) else c.c_int(v) if isinstance(v, int)
                                      else c.c_uint64(0) if v is None else probe.d.allocate(v) for v in raw]
                            outputs = []
                            for route in ('translated original', 'editable HIP'):
                                if route == 'translated original':
                                    probe.d.launch(fn, params, ((rows * 32 + 255) // 256, 1, 1), block=256)
                                else:
                                    data = c.create_string_buffer(raw[7]); probe.d.call('cuMemcpyHtoD_v2', params[7], data, len(raw[7]))
                                    bits = [struct.unpack('<I', struct.pack('<f', v.value))[0] if isinstance(v, c.c_float) else v.value for v in params]
                                    packed = (c.c_uint64 * 8)(*bits)
                                    assert probe.native.mc_support_launch(8, packed, rows, 1, None) == 0
                                probe.d.call('cuCtxSynchronize')
                                for j in (0, 1):
                                    if isinstance(raw[j], bytes): assert probe.d.read_checked(params[j]) == raw[j]
                                got = np.frombuffer(probe.d.read_checked(params[7]), '<f4').reshape(rows + 2, 32, 2)
                                assert np.all(got[rows:] == 991)
                                error = float(np.max(np.abs(got[:rows] - expected)))
                                assert np.isfinite(got).all() and error <= 2.e-6, (route, module, ragged, explicit, use_offset, base, scale, error)
                                outputs.append(got[:rows].copy())
                            delta = float(np.max(np.abs(outputs[0] - outputs[1])))
                            assert delta <= 2.e-6
                            records.append({'module': module, 'ragged': ragged, 'explicit_positions': explicit,
                                'base_offset': use_offset, 'base': base, 'scale': scale, 'rows': rows,
                                'cpu_max_abs_error': [float(np.max(np.abs(x - expected))) for x in outputs],
                                'native_original_max_abs_error': delta, 'abs_bound': 2.e-6, 'guards_inputs_and_tails': True})
                        finally:
                            while len(probe.d.allocations) > first:
                                pointer, _, _ = probe.d.allocations.pop(); probe.d.call('cuMemFree_v2', pointer)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--translation', type=Path, default=ROOT / 'experiments/megacapybara/results/20261030-full-ptx-forest-v7/receipt.json')
    ap.add_argument('--native', type=Path, default=ROOT / 'build/mcproto-integration/mc-forest-support.so')
    ap.add_argument('--stochastic', action='store_true', help='Also gate the newly reconstructed seeded child reorder')
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=False)
    paths = [Path(__file__), Path(__file__).with_name('forest_support.hip'), Path(__file__).with_name('forest_support_probe.py'), args.translation, args.native]
    report = {'passed': False, 'scope': 'Component fixtures only; no forest inference',
              'stochastic_reordering_requested': args.stochastic,
              'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, 'rope_checks': []}
    probe = None
    try:
        probe = Probe(args.translation, args.native); report['tree_checks'] = probe.checks
        report['device'] = probe.d.name; tree_suite(probe)
        if args.stochastic: stochastic_tree_suite(probe)
        rope_suite(probe, report['rope_checks'])
        assert not any(x in Path('/proc/self/maps').read_text() for x in ('libcuda.so', '/zluda/', 'libnvcuda.so'))
        report['cuda_zluda_loaded'] = False; report['passed'] = True
    except BaseException as exc:
        report['error'] = repr(exc); raise
    finally:
        if probe: probe.d.close()
        (args.out / 'receipt.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'passed': True, 'tree_cases': len(report['tree_checks']), 'rope_cases': len(report['rope_checks'])}))


if __name__ == '__main__': main()
