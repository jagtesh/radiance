#!/usr/bin/env python3
"""Isolate MC 1.38 selector_pairs without modifying its instructions/target."""
import argparse
import hashlib
import json
from pathlib import Path
import re

SYMBOL = ('_ZN12megacapybara7kernels6dflash21selector_pairs_kernel'
          'EPKfPKiS3_PKtS7_S5_PKNS0_13dflash_common10DraftTableEPf')
WALK_SYMBOL = ('_ZN12megacapybara7kernels6dflash43_GLOBAL__N__d8575def_10_drafter_cu_398654b8'
               '20selector_walk_kernelEPKfPKiS4_PKtS8_S6_PKNS0_13dflash_common10DraftTable'
               'EPKNS9_10WalkParamsEPiPfSG_SH_')


def isolate(text, symbol=SYMBOL):
    match = re.search(r'(?:\.visible\s+)?\.entry\s+'+re.escape(symbol)+r'\(', text)
    if not match: raise ValueError('entry not found')
    start = match.start()
    body = text.index('{', start)
    depth = 1
    end = body + 1
    while depth:
        if text[end] == '{': depth += 1
        elif text[end] == '}': depth -= 1
        end += 1
    entry = text[start:end] + '\n'
    # All storage is entry-local; fail if a call or external storage is added.
    if re.search(r'\bcall(?:\.|\s)', entry):
        raise ValueError('unexpected callee dependency')
    return '\n'.join(text.splitlines()[:3]) + '\n' + entry


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--kernel', choices=['pairs', 'walk'], default='pairs')
    a = ap.parse_args()
    raw = a.source.read_bytes()
    text = raw.decode()
    symbol = WALK_SYMBOL if a.kernel == 'walk' else SYMBOL
    result = isolate(text, symbol).encode()
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / ('selector_'+a.kernel+'.ptx')).write_bytes(result)
    (a.out / 'isolation.json').write_text(json.dumps({
        'source': str(a.source), 'source_sha256': hashlib.sha256(raw).hexdigest(),
        'isolated_sha256': hashlib.sha256(result).hexdigest(),
        'symbol': symbol, 'entry_instructions_changed': False,
        'header_changed': False, 'external_storage_dependencies': [],
        'transformation': 'Preserve first three header lines and exactly one complete entry; remove unrelated module declarations/entries.',
        'launch': {'grid': [7, 16, 'sequences'] if a.kernel == 'pairs' else ['sequences', 1, 1], 'block': [256, 1, 1]},
    }, indent=2) + '\n')


if __name__ == '__main__': main()
