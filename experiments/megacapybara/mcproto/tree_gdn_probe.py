#!/usr/bin/env python3
"""Check every tree GDN node against pre-change Radiance serial-path arithmetic."""
import argparse
from array import array
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'ptx-port'))
from driver_probe import Driver

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / 'build/mcproto-integration'
SHEAD = 16400


def ints(values):
    return array('i', values).tobytes()


def bf(values):
    out = array('H')
    for value in values:
        u, = struct.unpack('<I', struct.pack('<f', value))
        out.append((u + 0x7fff + ((u >> 16) & 1)) >> 16)
    return out.tobytes()


def wave(n, seed, amplitude):
    return (amplitude * math.sin((i + seed * 17) * .073) for i in range(n))


def fixture(parents, H, Hg, seed):
    lengths = [len(p) for p in parents]
    N, T, D = len(parents), sum(lengths), (2 * Hg + H) * 128
    state_head = array('f', wave(16384, seed + 11, .03))
    state_head.extend([-991.0] * (SHEAD - 16384))
    state = (state_head * (9 * N * H)).tobytes()
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    raw = [bf(wave(T * D, seed, 1.2)), bf(wave(D * 4, seed + 1, .4)),
           bf(wave(D, seed + 2, .1)), bf(wave(N * D * 10, seed + 3, .7)),
           ints(range(N)), bf(wave(T * H, seed + 4, .8)),
           bf(wave(T * H, seed + 5, 1.5)),
           array('f', (-2 + v for v in wave(H, seed + 6, .3))).tobytes(),
           array('f', wave(H, seed + 7, .1)).tobytes(), state,
           ints(s * 9 + t for s in range(N) for t in range(8)), ints([1] * N),
           ints(cu), bf(wave(T * H * 128, seed + 8, 1.1)),
           array('f', (1 + v for v in wave(128, seed + 9, .2))).tobytes(),
           b'\x91' * (T * H * 128 * 2), b'\x91' * (T * H * 128),
           b'\x91' * (T * H * 4), ints(p for row in parents for p in row),
           ints(s * 9 + 8 for s in range(N)), ints([0] * (N * Hg))]
    return raw, cu


def gather(data, rows, width):
    return b''.join(data[r * width:(r + 1) * width] for r in rows)


def path(parents, node):
    rows = []
    while node >= 0:
        rows.append(node)
        node = parents[node]
    return rows[::-1]


def serial_input(raw, seq, rows, H, Hg):
    D = (2 * Hg + H) * 128
    out = raw.copy()
    for field, width in ((0, D * 2), (5, H * 2), (6, H * 2), (13, H * 128 * 2)):
        out[field] = gather(raw[field], rows, width)
    out[3] = gather(raw[3], [seq], D * 10 * 2)
    out[4], out[10], out[11], out[12] = ints([0]), ints(range(8)), ints([1]), ints([0, len(rows)])
    anchor = gather(raw[9], [seq * 9 + 8], H * SHEAD * 4)
    out[9] = anchor * 9
    out[15], out[16], out[17] = b'\x91' * (len(rows) * H * 128 * 2), b'\x91' * (len(rows) * H * 128), b'\x91' * (len(rows) * H * 4)
    out[18], out[19], out[20] = ints([-1] + list(range(len(rows) - 1))), ints([0]), ints([0] * Hg)
    return out


class Probe:
    def __init__(self, tree, stock, compact=False):
        self.compact = compact
        self.d = Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'), hip_mode=True)
        self.tree, self.stock = c.CDLL(str(tree)), c.CDLL(str(stock))
        for lib in (self.tree, self.stock):
            lib.mc_tree_gdn_launch.argtypes = [c.POINTER(c.c_uint64)] + [c.c_int] * 4 + [c.c_void_p]
            lib.mc_tree_gdn_launch.restype = c.c_int
        self.tree.mc_tree_gdn_commit.argtypes = [c.POINTER(c.c_uint64)] + [c.c_int] * 3 + [c.c_void_p]
        self.tree.mc_tree_gdn_commit.restype = c.c_int
        if compact:
            self.tree.mc_tree_gdn_compact_commit.argtypes = self.tree.mc_tree_gdn_commit.argtypes
            self.tree.mc_tree_gdn_compact_commit.restype = c.c_int

    def invoke(self, raw, H, Hg, N, mode, stock=False, commit=False):
        first = len(self.d.allocations)
        try:
            raw = raw.copy()
            compact_forward = self.compact and mode == 1 and not stock and not commit
            if compact_forward:
                # No per-node full-state writes in compact mode. Keep the reference
                # allocation poisoned to catch accidental use of those slots.
                T = len(raw[18]) // 4
                raw.append(b'\x91' * (T * H * 648 * 4))
            ptr = [self.d.allocate(v) for v in raw]
            pointers = (c.c_uint64 * len(ptr))(*(p.value for p in ptr))
            if commit:
                fn = self.tree.mc_tree_gdn_compact_commit if self.compact else self.tree.mc_tree_gdn_commit
                rc = fn(pointers, N, H, Hg, None)
                writable = (8, 9)
            else:
                lib = self.stock if stock else self.tree
                rc = lib.mc_tree_gdn_launch(pointers, N, H, Hg, 2 if compact_forward else mode, None)
                writable = (3, 9, 15, 16, 17, 20) if mode == 0 else ((15, 16, 17, 21) if compact_forward else (9, 15, 16, 17))
            if rc:
                raise RuntimeError(f'launch returned {rc}')
            self.d.call('cuCtxSynchronize')
            result = [self.d.read_checked(p) for p in ptr]
            for i, (before, after) in enumerate(zip(raw, result)):
                if i not in writable:
                    assert before == after, f'input mutation {i}'
            return result
        finally:
            while len(self.d.allocations) > first:
                pointer, _, _ = self.d.allocations.pop()
                self.d.call('cuMemFree_v2', pointer)


def check(probe, parents, H, Hg, seed):
    raw, cu = fixture(parents, H, Hg, seed)
    state_width, D = H * SHEAD * 4, (2 * Hg + H) * 128
    tree_input = raw.copy()
    if probe.compact:
        # Actually allocate just one anchor per sequence. Guarded allocations
        # catch accidental reads/writes through the old full-state slot map.
        tree_input[9] = gather(raw[9], [s * 9 + 8 for s in range(len(parents))], state_width)
        tree_input[19] = ints(range(len(parents)))
    tree = probe.invoke(tree_input, H, Hg, len(parents), 1)
    nodes, commits, continuations = 0, 0, 0
    for seq, row_parents in enumerate(parents):
        assert gather(tree[9], [seq if probe.compact else seq * 9 + 8], state_width) == gather(raw[9], [seq * 9 + 8], state_width), 'anchor changed'
        expected = {-1: (gather(raw[9], [seq * 9 + 8], state_width),
                          b''.join(raw[3][((seq * D + ch) * 10) * 2:((seq * D + ch) * 10 + 3) * 2] for ch in range(D)))}
        for node in range(len(row_parents)):
            local = path(row_parents, node)
            serial_raw = serial_input(raw, seq, [cu[seq] + p for p in local], H, Hg)
            reference = probe.invoke(serial_raw, H, Hg, 1, 0, stock=True)
            # Default template must remain byte-identical to the pre-change body.
            current = probe.invoke(serial_raw, H, Hg, 1, 0)
            assert current == reference, 'linear path changed relative to HEAD'
            state = gather(reference[9], [len(local) - 1], state_width)
            if not probe.compact:
                assert gather(tree[9], [seq * 9 + node], state_width) == state, (seed, seq, node, 'state')
            for field, width in ((15, H * 128 * 2), (16, H * 128), (17, H * 4)):
                assert gather(tree[field], [cu[seq] + node], width) == gather(reference[field], [len(local) - 1], width), (seed, seq, node, field)
            # Last three inputs in serial's rolling convolution cache.
            offset = len(local) - 1
            conv = b''.join(reference[3][(ch * 10 + offset) * 2:(ch * 10 + offset + 3) * 2] for ch in range(D))
            expected[node] = state, conv
            nodes += 1
        for selected, (state, conv) in expected.items():
            # Select just this sequence's path. Other sequences roll the whole round back.
            picks = [-1] * len(parents); picks[seq] = selected
            inputs = [tree[9], raw[10], tree[19], raw[0], raw[3], raw[12], raw[18], ints(picks),
                      b'\x91' * (len(parents) * state_width), b'\x91' * (len(parents) * D * 3 * 2)]
            if probe.compact: inputs.append(tree[21])
            committed = probe.invoke(inputs, H, Hg, len(parents), 0, commit=True)
            assert gather(committed[8], [seq], state_width) == state, (seed, seq, selected, 'commit state')
            assert gather(committed[9], [seq], D * 3 * 2) == conv, (seed, seq, selected, 'commit conv')
            commits += 1
            local = path(row_parents, selected)
            if len(local) < 8:
                # Warm continuation must equal the original kernel on the complete selected
                # path followed by a fresh token, rather than only comparing copied buffers.
                fresh, _ = fixture([[-1]], H, Hg, seed + 1000 + selected)
                for field in (1, 2, 7, 8, 14): fresh[field] = raw[field]
                carry = fresh.copy(); carry[9] = state * 9
                history = bytearray(D * 10 * 2)
                for ch in range(D): history[ch * 20:ch * 20 + 6] = conv[ch * 6:ch * 6 + 6]
                carry[3] = bytes(history)
                # Use the unchanged full-state path to check continuation from
                # the compact commit; compact forward itself is covered above.
                was_compact = probe.compact
                probe.compact = False
                try:
                    got_next = probe.invoke(carry, H, Hg, 1, 1)
                finally:
                    probe.compact = was_compact
                serial_next = serial_input(raw, seq, [cu[seq] + p for p in local], H, Hg)
                for field in (0, 5, 6, 13): serial_next[field] += fresh[field]
                length = len(local) + 1
                serial_next[12] = ints([0, length])
                for field, width in ((15, H * 128 * 2), (16, H * 128), (17, H * 4)):
                    serial_next[field] = b'\x91' * (length * width)
                expected_next = probe.invoke(serial_next, H, Hg, 1, 0, stock=True)
                assert gather(got_next[9], [0], state_width) == gather(expected_next[9], [length - 1], state_width), (seed, seq, selected, 'continuation state')
                for field, width in ((15, H * 128 * 2), (16, H * 128), (17, H * 4)):
                    assert got_next[field] == gather(expected_next[field], [length - 1], width), (seed, seq, selected, 'continuation', field)
                continuations += 1
    return {'parents': parents, 'heads': H, 'key_heads': Hg, 'seed': seed, 'nodes': nodes, 'commits': commits,
            'warm_continuations': continuations,
            'all_node_state_bf16_fp8_scales_exact': True, 'linear_HEAD_exact': True, 'guards_inputs': True}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--build-dir', type=Path, default=BUILD)
    ap.add_argument('--compact', action='store_true')
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=False)
    build = args.build_dir.resolve()
    tree, stock = build / 'mctree-gdn-probe.so', build / 'mctree-gdn-stock.so'
    files = [tree, stock, build / 'tree-gdn-stock/stock-kernel.hip', Path(__file__),
             Path(__file__).with_suffix('.hip'), ROOT / 'libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip',
             ROOT / 'libr4d/r4d_gdn_conv_tap.h']
    report = {'passed': False, 'scope': 'Fused GDN tree component only; no attention/KV/engine forest',
              'compact_anchor_replay': args.compact,
              'reference_commit': subprocess.check_output(['git', 'rev-parse', 'ce6875a'], text=True).strip(),
              'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, 'checks': []}
    probe = None
    try:
        probe = Probe(tree, stock, args.compact); report['device'] = probe.d.name
        topologies = [[[]], [[-1]], [[-1, -1, -1]], [[-1, 0, 1, 2, 3, 4, 5, 6]],
                      [[-1, 0, 1, 2, 3, 4, 5, 0]], [[-1, 0, 1, 2, 3, 4, 5, 5]],
                      [[-1, 0, 0, 1, 1, 2, 2, 3]],
                      [[-1, 0, 0, 2, 1, 3, -1, 6], [], [-1, -1, 0, 1, 2, 3, 4]]]
        for H, Hg in ((6, 2), (48, 16)):
            for seed in (17, 93):
                for parents in topologies:
                    report['checks'].append(check(probe, parents, H, Hg, seed))
        # Invalid self/forward/out-of-range parents refuse the entire sequence before writing.
        for parents in ([[0]], [[-2]], [[-1, 2]]):
            raw, _ = fixture(parents, 6, 2, 31)
            actual = probe.invoke(raw, 6, 2, 1, 1)
            assert actual[:len(raw)] == raw, 'invalid tree wrote output'
            if args.compact: assert actual[-1] == b'\x91' * len(actual[-1]), 'invalid tree wrote factors'
        report['invalid_parent_cases'] = 3
        bad_commits = 0
        for parents, selected in (([[0]], 0), ([[-2]], 0), ([[-1, 2]], 0),
                                  ([[-1]], -2), ([[-1]], 1)):
            raw, _ = fixture(parents, 6, 2, 31)
            inputs = [raw[9], raw[10], raw[19], raw[0], raw[3], raw[12], raw[18], ints([selected]),
                      b'\x91' * (6 * SHEAD * 4), b'\x91' * ((2 * 2 + 6) * 128 * 3 * 2)]
            if args.compact: inputs.append(b'\x91' * (len(parents[0]) * 6 * 648 * 4))
            assert probe.invoke(inputs, 6, 2, 1, 0, commit=True) == inputs, 'invalid commit wrote output'
            bad_commits += 1
        report['invalid_commit_cases'] = bad_commits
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
                      'warm_continuations': sum(v['warm_continuations'] for v in report['checks'])}))


if __name__ == '__main__':
    main()
