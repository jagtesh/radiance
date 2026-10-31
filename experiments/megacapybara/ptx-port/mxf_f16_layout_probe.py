#!/usr/bin/env python3
"""CPU gate for the candidate's fragment repacking; no device or arithmetic claim."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lower_mxf import TYPES
from mxf_probe import packed, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(passed=False, scope=__doc__, checks=[], sha256={
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(__file__).with_name('lower_mxf_f16.py'),
                  Path(__file__).with_name('mxf_probe.py'))})
    try:
        rng = np.random.default_rng(931710)
        for kind, (e, m, _) in TYPES.items():
            # Exhaust all finite operand encodings in a separate representability
            # check; randomized layout values catch row/column permutations.
            codes = np.arange(1 << (1 + e + m), dtype=np.uint32)
            if kind == 'e4m3':
                codes = codes[(codes & 127) != 127]
            decoded = values(codes, kind)
            assert np.array_equal(decoded.view('<u4'),
                                  decoded.astype(np.float16).astype(np.float32).view('<u4'))
            for trial in range(16):
                a = rng.choice(codes, size=(1, 16, 32))
                b = rng.integers(0, 256, size=(1, 32, 8), dtype=np.uint32)
                b[(b & 127) == 127] = 0
                af, bf = packed(a, b, kind)
                dense_a, dense_b = values(a, kind)[0], values(b, 'e4m3')[0]
                for lane in range(32):
                    group, col = divmod(lane, 4)
                    for khalf in range(2):
                        for operand, count in (('a', 4), ('b', 2)):
                            for reg in range(count):
                                kgroup = reg // 2 if operand == 'a' else reg
                                source = (lane & 28) + (col >> 1) + 2 * kgroup
                                original = 2 * khalf + reg % 2 if operand == 'a' else khalf
                                word = int((af if operand == 'a' else bf)[0, source, original])
                                for component in range(2):
                                    code = (word >> ((col & 1) * 16 + component * 8)) & 255
                                    if operand == 'a' and kind == 'e2m1':
                                        code >>= 2
                                    actual = values(np.array(code, dtype=np.uint32), kind if operand == 'a' else 'e4m3')
                                    k = 16 * khalf + 8 * kgroup + 2 * col + component
                                    expected = dense_a[group + 8 * (reg % 2), k] if operand == 'a' else dense_b[k, group]
                                    assert actual.view('<u4') == expected.view('<u4'), (kind, trial, lane, operand, reg, component)
                report['checks'].append(dict(format=kind, trial=trial, layout_exact=True))
        report['passed'] = True
    except BaseException as exc:
        report['error'] = repr(exc)
        raise
    finally:
        (args.out / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(passed=True, cases=len(report['checks']))))


if __name__ == '__main__':
    main()
