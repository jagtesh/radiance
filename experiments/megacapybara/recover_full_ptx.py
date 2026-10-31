#!/usr/bin/env python3
"""Recover every compressed fatbin PTX module with official cuobjdump, without startup."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path
import re
import subprocess
import sys

from host_parity_audit import checked_image
sys.path.insert(0, str(Path(__file__).with_name('ptx-port')))
from migrate_ptx import entry_spans


def sha(data): return hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--engine', type=Path, default=Path('build/megacapybara-release/unpacked-v1.38/MegaCapybara/megacapybara'))
    ap.add_argument('--cuobjdump', required=True, type=Path)
    ap.add_argument('--dump', type=Path, help='Existing complete --dump-ptx output; hash is recorded')
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args(); image = checked_image(args.engine)
    args.out.mkdir(parents=True, exist_ok=False)
    raw = args.dump.read_bytes() if args.dump else subprocess.check_output([str(args.cuobjdump), '--dump-ptx', str(args.engine)])
    modules, entries = [], []
    for part in re.split(rb'\nFatbin (?:ptx|elf) code:\n=+\n', raw):
        if b'\n.version ' not in part: continue
        identifier, = re.findall(rb'^identifier = (.+)$', part, re.M)
        text = part[part.index(b'.version '):].rstrip() + b'\n'
        number = len(modules); name = f'full-{number:03d}.ptx.xz'
        packed = lzma.compress(text, preset=6); (args.out / name).write_bytes(packed)
        mods = {'file': name, 'identifier': identifier.decode(), 'sha256': sha(packed),
                'uncompressed_sha256': sha(text), 'bytes': len(text), 'packed_bytes': len(packed),
                'provenance': 'Official cuobjdump --dump-ptx, compressed fatbin PTX; declarations/instructions unchanged'}
        source = text.decode()
        spans = entry_spans(source); mods['entries'] = len(spans); modules.append(mods)
        names = [s[0] for s in spans]
        demangled = subprocess.check_output(['c++filt'], input='\n'.join(names)+'\n', text=True).splitlines()
        for (symbol, start, end), signature in zip(spans, demangled):
            entries.append({'module': name, 'symbol': symbol, 'signature': signature,
                            'entry_sha256': sha(source[start:end].encode())})
    assert len(modules) == 22, len(modules)
    old = json.loads(Path(__file__).with_name('recovered-v1.38').joinpath('manifest.json').read_text())
    previous = {e['symbol'] for e in old['kernel_entries']}; current = {e['symbol'] for e in entries}
    assert previous <= current, 'Full extraction lost previously recovered kernels'
    report = {'engine_sha256': sha(image), 'engine_executed': False, 'gpu_initialized': False,
              'cuobjdump_sha256': sha(args.cuobjdump.read_bytes()),
              'dump_sha256': sha(raw), 'source_sha256': sha(Path(__file__).read_bytes()),
              'ptx_modules': modules, 'kernel_entries': entries,
              'total_entries': len(entries), 'unique_entries': len(current),
              'previously_recovered': len(previous), 'new_unique_entries': len(current - previous),
              'limits': ['PTX is not original C++ source.', 'Extraction does not establish execution or correctness.']}
    license_path = Path(__file__).with_name('recovered-v1.38') / 'LICENSE.MegaCapybara.txt'
    (args.out / license_path.name).write_bytes(license_path.read_bytes())
    (args.out / 'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('total_entries', 'unique_entries', 'previously_recovered', 'new_unique_entries')}))


if __name__ == '__main__': main()
