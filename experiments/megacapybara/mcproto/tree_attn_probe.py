#!/usr/bin/env python3
"""Parent-masked attention versus pre-change serial paths, FP64 and sibling poison."""
import argparse
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'ptx-port'))
from driver_probe import Driver
from tree_gdn_probe import path

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / 'build/mcproto-integration'


def i32(values):
    return np.asarray(values, dtype='<i4').tobytes()


def bf16(values):
    bits = np.asarray(values, dtype='<f4').view('<u4')
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype('<u2')


def bf_float(raw):
    return (np.frombuffer(raw, dtype='<u2').astype('<u4') << 16).view('<f4').astype(np.float64)


FP8 = np.asarray([((-1 if i & 128 else 1) *
                  ((i & 7) / 512 if (i & 0x78) == 0 else
                   (1 + (i & 7) / 8) * 2.0 ** (((i >> 3) & 15) - 7)))
                  for i in range(256)], dtype=np.float64)
FP8[127] = FP8[255] = np.nan


def pack_cache(records, bt, nblocks, H, fp8, fill=0):
    cache = np.full((nblocks, H, 16, 512), fill, dtype='u1' if fp8 else '<u2')
    for seq, row in enumerate(records):
        for tok in range(len(row)):
            cache[bt[seq, tok // 16], :, tok % 16, :] = row[tok]
    return cache.tobytes()


class Probe:
    def __init__(self, tree, stock):
        self.d = Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'), hip_mode=True)
        self.tree, self.stock = c.CDLL(str(tree)), c.CDLL(str(stock))
        for lib in (self.tree, self.stock):
            lib.mc_tree_attn_launch.argtypes = [c.POINTER(c.c_uint64)] + [c.c_int] * 10 + [c.c_void_p]
            lib.mc_tree_attn_launch.restype = c.c_int
        self.tree.mc_tree_kv_commit.argtypes = [c.POINTER(c.c_uint64)] + [c.c_int] * 4 + [c.c_void_p]
        self.tree.mc_tree_kv_commit.restype = c.c_int

    def invoke(self, raw, geometry, stock=False, commit=False):
        first = len(self.d.allocations)
        try:
            ptr = [self.d.allocate(v) for v in raw]
            pointers = (c.c_uint64 * len(ptr))(*(p.value for p in ptr))
            if commit:
                rc = self.tree.mc_tree_kv_commit(pointers, *geometry, None)
                writable = (6, 8)
            else:
                lib = self.stock if stock else self.tree
                rc = lib.mc_tree_attn_launch(pointers, *geometry, None)
                writable = (7, 8)
            if rc: raise RuntimeError(f'launch returned {rc}')
            self.d.call('cuCtxSynchronize')
            result = [self.d.read_checked(p) for p in ptr]
            for i, (before, after) in enumerate(zip(raw, result)):
                if i not in writable: assert before == after, f'input mutation {i}'
            return result
        finally:
            while len(self.d.allocations) > first:
                pointer, _, _ = self.d.allocations.pop()
                self.d.call('cuMemFree_v2', pointer)


def error(got, ref):
    delta = got - ref
    assert np.isfinite(got).all(), 'nonfinite attention output'
    relative = float(np.linalg.norm(delta) / max(np.linalg.norm(ref), 1e-30))
    maximum = float(np.max(np.abs(delta)))
    # Declared before the run; same scale as existing approximate-f16 attention tests.
    assert relative < .006, ('relative L2', relative)
    assert np.all(np.abs(delta) <= .01 + .014 * np.abs(ref)), ('absolute error', maximum)
    return relative, maximum


def check(probe, prefixes, parents, H, fp8, pf16, splits, window, seed):
    rng = np.random.default_rng(seed)
    N, lengths = len(parents), [len(p) for p in parents]
    rows, qh = sum(lengths), H * 6
    cu = np.cumsum([0] + lengths).tolist()
    ctx = [p + n for p, n in zip(prefixes, lengths)]
    maxb = (max(ctx) + 15) // 16 + 1
    nblocks = N * maxb + 3
    bt = rng.permutation(nblocks)[:N * maxb].astype('<i4').reshape(N, maxb)
    records = []
    for count in ctx:
        shape = (count, H, 512)
        if fp8:
            # All selected codes are finite, positive and negative, with magnitudes <= 2.
            codes = rng.integers(0, 65, size=shape, dtype=np.uint8)
            codes |= rng.integers(0, 2, size=shape, dtype=np.uint8) << 7
            records.append(codes)
        else:
            records.append(bf16(rng.normal(0, .6, size=shape)))
    cache = pack_cache(records, bt, nblocks, H, fp8)
    q = bf16(rng.normal(0, .5, size=(rows, qh, 256)))
    depth = [len(path(p, i)) - 1 for p in parents for i in range(len(p))]
    masks = [sum(1 << j for j in path(p, i)) for p in parents for i in range(len(p))]
    kd = rng.uniform(.6, 1.4, size=(N, H)).astype('<f4')
    vd = rng.uniform(.6, 1.4, size=(N, H)).astype('<f4')
    scratch = b'\x91' * (rows * qh * splits * (256 * (2 if pf16 else 4) + 8))
    raw = [q.tobytes(), cache, bt.tobytes(), i32(ctx), kd.tobytes(), vd.tobytes(), i32(cu),
           b'\x91' * (rows * qh * 256 * 2), scratch,
           np.asarray(masks, dtype='<u8').tobytes(), i32(depth)]
    geometry = (N, rows, max(lengths), H, maxb, splits, window, fp8, pf16, 1)
    actual = probe.invoke(raw, geometry)
    native_parents = all(p and p[0] == -1 and all(0 <= v < j for j, v in enumerate(p[1:], 1))
                         for p in parents)
    if native_parents:
        native = raw.copy()
        native[9] = i32([p for ps in parents for p in ps])
        native[10] = i32([-991] * rows)  # Supplied depths must be ignored.
        assert probe.invoke(native, geometry[:-1] + (2,))[7] == actual[7], 'native parent mask/depth mismatch'
    output = bf_float(actual[7]).reshape(rows, qh, 256)
    linear_geometry = geometry[:-1] + (0,)
    old_linear = probe.invoke(raw, linear_geometry, stock=True)
    current_linear = probe.invoke(raw, linear_geometry)
    assert old_linear[7] == current_linear[7], 'default linear output changed relative to HEAD'
    peak_rel, peak_abs, nodes, commits, poisoned = 0., 0., 0, 0, 0
    for seq, row_parents in enumerate(parents):
        decoded = FP8[records[seq]] if fp8 else bf_float(records[seq].tobytes()).reshape(records[seq].shape)
        qf = bf_float(q.tobytes()).reshape(q.shape)
        for node in range(len(row_parents)):
            ancestry = path(row_parents, node)
            logical_pos = prefixes[seq] + len(ancestry) - 1
            visible = [i for i in range(prefixes[seq]) if not window or i >= logical_pos - window + 1]
            visible += [prefixes[seq] + p for p in ancestry if not window or prefixes[seq] + depth[cu[seq] + p] >= logical_pos - window + 1]
            k = decoded[visible, :, :256]
            v = decoded[visible, :, 256:]
            reference = []
            for h in range(qh):
                kh = h // 6
                scores = (k[:, kh] @ qf[cu[seq] + node, h]) * (float(kd[seq, kh]) / 16)
                probability = np.exp(scores - max(scores)); probability /= sum(probability)
                reference.append((probability @ v[:, kh]) * float(vd[seq, kh]))
            rel, absolute = error(output[cu[seq] + node], np.asarray(reference))
            peak_rel, peak_abs = max(peak_rel, rel), max(peak_abs, absolute)
            # Run this node as the last query of its own compact, serial KV path.
            serial_records = [np.concatenate([records[seq][:prefixes[seq]], records[seq][np.asarray(ancestry) + prefixes[seq]]])]
            serial = raw.copy()
            serial[0] = q[cu[seq] + node:cu[seq] + node + 1].tobytes()
            serial[1] = pack_cache(serial_records, bt[seq:seq + 1], nblocks, H, fp8)
            serial[2], serial[3], serial[4], serial[5], serial[6] = bt[seq:seq + 1].tobytes(), i32([len(serial_records[0])]), kd[seq:seq + 1].tobytes(), vd[seq:seq + 1].tobytes(), i32([0, 1])
            serial[7] = b'\x91' * (qh * 256 * 2)
            serial[8] = b'\x91' * (qh * splits * (256 * (2 if pf16 else 4) + 8))
            serial[9], serial[10] = np.asarray([1], dtype='<u8').tobytes(), i32([0])
            ref_serial = probe.invoke(serial, (1, 1, 1, H, maxb, splits, window, fp8, pf16, 0), stock=True)
            rel, absolute = error(output[cu[seq] + node], bf_float(ref_serial[7]).reshape(qh, 256))
            peak_rel, peak_abs = max(peak_rel, rel), max(peak_abs, absolute)
            # Poison every invisible finite key/value. This query must remain byte-identical.
            bad_records = [r.copy() for r in records]
            invisible = [i for i in range(ctx[seq]) if i not in visible]
            bad_records[seq][invisible] = 112 if fp8 else bf16([64.])[0]
            poisoned_raw = raw.copy(); poisoned_raw[1] = pack_cache(bad_records, bt, nblocks, H, fp8)
            poison_result = probe.invoke(poisoned_raw, geometry)
            width = qh * 256 * 2; offset = (cu[seq] + node) * width
            if actual[7][offset:offset + width] != poison_result[7][offset:offset + width]:
                diagnostics = {}
                for part, sl in (('K', slice(0, 256)), ('V', slice(256, 512))):
                    part_records = [r.copy() for r in records]
                    part_records[seq][invisible, :, sl] = 112 if fp8 else bf16([64.])[0]
                    part_raw = raw.copy(); part_raw[1] = pack_cache(part_records, bt, nblocks, H, fp8)
                    got = probe.invoke(part_raw, geometry)[7][offset:offset + width]
                    delta = bf_float(got) - bf_float(actual[7][offset:offset + width])
                    diagnostics[part] = {'changed': int(np.count_nonzero(delta)), 'max_absolute': float(np.max(np.abs(delta)))}
                raise AssertionError(('sibling/window leak', seq, node, diagnostics))
            poisoned += 1; nodes += 1
        for pick in range(-1, len(row_parents)):
            picks = [-1] * N; picks[seq] = pick
            selected_records = [records[s][:prefixes[s]] for s in range(N)]
            ancestry = path(row_parents, pick)
            selected_records[seq] = np.concatenate([records[seq][:prefixes[seq]], records[seq][np.asarray(ancestry, dtype=int) + prefixes[seq]]])
            committed_ctx = [len(r) for r in selected_records]
            dest_bt = np.roll(bt, 1, axis=1).copy()
            expected = pack_cache(selected_records, dest_bt, nblocks, H, fp8, fill=0x91 if fp8 else 0x9191)
            commit_raw = [cache, bt.tobytes(), i32(ctx), i32(cu), i32([p for ps in parents for p in ps]),
                          i32(picks), b'\x91' * len(cache), dest_bt.tobytes(), b'\x91' * (N * 4)]
            result = probe.invoke(commit_raw, (N, H, maxb, fp8), commit=True)
            assert result[6] == expected and result[8] == i32(committed_ctx), ('KV commit', seq, pick)
            commits += 1
    return {'prefixes': prefixes, 'parents': parents, 'kv_heads': H, 'fp8': bool(fp8), 'fp16_partials': bool(pf16),
            'splits': splits, 'window': window, 'nodes': nodes, 'commits': commits, 'poison_checks': poisoned,
            'peak_relative_l2': peak_rel, 'peak_absolute_error': peak_abs,
            'linear_HEAD_exact': True, 'kv_commit_exact': True, 'poison_exact': True, 'guards_inputs': True,
            'native_parent_mask_depth_exact': native_parents}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--build-dir', type=Path, default=BUILD)
    ap.add_argument('--tree-nodes', type=int, choices=(8, 16), default=8)
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=False)
    build = args.build_dir.resolve()
    tree, stock = build / 'mctree-attn-probe.so', build / 'mctree-attn-stock.so'
    files = [tree, stock, build / 'tree-gdn-stock/stock-attn.hip', Path(__file__), Path(__file__).with_suffix('.hip'),
             ROOT / 'libr4d/r4d_attn_decode_h256_gqa6.hip', ROOT / 'libr4d/r4d_attn_prefill_h256_gqa6.hip', ROOT / 'libr4d/r4d.h']
    report = {'passed': False, 'scope': 'h256/gqa6 attention/KV components; supplied logical depths; no engine RoPE/forest graph',
              'reference_commit': subprocess.check_output(['git', 'rev-parse', 'ce6875a'], text=True).strip(),
              'numeric_gate': {'relative_l2_lt': .006, 'absolute_le': '.01 + .014*abs(reference)'},
              'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, 'checks': []}
    probe = None
    try:
        probe = Probe(tree, stock); report['device'] = probe.d.name
        cases = [([0], [[-1]], 1, 1), ([1], [[-1, -1, -1]], 1, 4),
                 ([15], [[-1, 0, 1, 2, 3, 4, 5, 0]], 4, 4),
                 ([16], [[-1, 0, 1, 2, 3, 4, 5, 5]], 4, 2),
                 ([29], [[-1, 0, 0, 1, 1, 2, 2, 3]], 4, 1),
                 ([257, 31, 7], [[-1, 0, 0, 2, 1, 3, -1, 6], [], [-1, 0, 0]], 4, 16)]
        if args.tree_nodes == 16:
            cases = [([15], [[-1] + list(range(15))], 4, 4),
                     ([16], [[-1] + list(range(14)) + [13]], 4, 2),
                     ([257], [[-1] + [(i-1)//2 for i in range(1,16)]], 4, 16)]
        report['tree_nodes'] = args.tree_nodes
        for fp8 in (0, 1):
            for pf16 in (0, 1):
                for window in (0, 1, 3, 32):
                    for n, (prefix, parents, H, splits) in enumerate(cases):
                        report['checks'].append(check(probe, prefix, parents, H, fp8, pf16, splits, window, 707 + n))
        report['passed'] = True
    except BaseException as exc:
        report['error'] = str(exc)
        raise
    finally:
        if probe: probe.d.close()
        (args.out / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'passed': True, 'fixtures': len(report['checks']),
                     'nodes': sum(v['nodes'] for v in report['checks']),
                     'commits': sum(v['commits'] for v in report['checks']),
                     'max_relative_l2': max(v['peak_relative_l2'] for v in report['checks'])}))


if __name__ == '__main__': main()
