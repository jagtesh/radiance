#!/usr/bin/env python3
"""Resolve r4d_emit diagnostic addresses; this is not a complete dispatch trace."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess


def summarize(directory):
    mappings = []
    for line in (directory/'process-maps.txt').read_text().splitlines():
        fields = line.split()
        if len(fields) < 6 or not fields[-1].endswith('/libr4d.so'):
            continue
        start, end = (int(x, 16) for x in fields[0].split('-'))
        mappings.append((start, end, int(fields[2], 16), fields[-1]))
    if not mappings:
        raise ValueError('no libr4d mapping in diagnostic receipt')
    # The zero-offset mapping is the ELF load base for this bundle. Resolve
    # exact symbol addresses only; a nearest-symbol guess can mislabel a stub.
    base = next(start for start, _, offset, _ in mappings if offset == 0)
    library = mappings[0][3]
    pinned = json.loads((directory/'launch.json').read_text())['sha256'][str(Path(library).resolve())]
    with open(library, 'rb') as source:
        actual = hashlib.file_digest(source, 'sha256').hexdigest()
    if actual != pinned:
        raise ValueError('mapped library differs from the pinned diagnostic artifact')
    symbols = {}
    for line in subprocess.check_output(['nm', '-an', library], text=True).splitlines():
        match = re.match(r'^([0-9a-f]+) \S (.*)', line)
        if match:
            symbols[int(match[1], 16)] = match[2]
    counts, unresolved = Counter(), Counter()
    for line in (directory/'server.log').read_text().splitlines():
        match = re.search(r'\[r4d\] emit (0x[0-9a-f]+) grid=(\S+) block=(\S+) lds=(\d+)', line)
        if not match:
            continue
        address = int(match[1], 16)
        name = symbols.get(address-base) if any(a <= address < b for a, b, _, _ in mappings) else None
        if name is None:
            unresolved[match[1]] += 1
        else:
            counts[(name, match[2], match[3], int(match[4]))] += 1
    return {'library': library, 'library_sha256': actual, 'base': hex(base), 'unresolved_emits': dict(unresolved),
            'dispatches': [dict(symbol=k[0], grid=k[1], block=k[2], lds=k[3], observed_launches=v)
                           for k, v in counts.most_common()],
            'complete_dispatch_coverage': False,
            'scope': 'Host r4d_emit submissions, including graph capture; not replay counts or execution timing. Direct HIP launches, including MXFP4 decode, are absent.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    (args.directory/'dispatch-summary.json').write_text(json.dumps(summarize(args.directory), indent=2)+'\n')
