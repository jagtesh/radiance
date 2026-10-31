#!/usr/bin/env python3
"""Inventory and translate recovered PTX entries; never execute unvalidated kernels."""
import argparse
import ctypes as c
import hashlib
import json
import lzma
import os
from pathlib import Path
import re
import signal
import sqlite3
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
RECOVERED = ROOT / 'experiments/megacapybara/recovered-v1.38'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def entry_spans(text):
    """Keep all non-entry declarations/functions, removing only other complete entries."""
    spans = []
    for m in re.finditer(r'(?:\.visible\s+)?\.entry\s+(\S+)\s*\(', text):
        body = text.index('{', m.end()); depth, end = 1, body + 1
        while depth:
            if end >= len(text): raise ValueError('unclosed entry')
            depth += (text[end] == '{') - (text[end] == '}'); end += 1
        spans.append((m[1], m.start(), end))
    if len({s[0] for s in spans}) != len(spans): raise ValueError('duplicate entry')
    return spans


def isolate_module(text, symbol, spans=None):
    spans = entry_spans(text) if spans is None else spans
    if symbol not in {s[0] for s in spans}: raise ValueError('entry absent')
    chunks, cursor = [], 0
    for name, start, end in spans:
        chunks.append(text[cursor:start])
        if name == symbol: chunks.append(text[start:end])
        cursor = end
    chunks.append(text[cursor:])
    return ''.join(chunks)


def module_text(recovered, name):
    data = (recovered / name).read_bytes()
    return (lzma.decompress(data) if name.endswith('.xz') else data).decode()


def inventory(recovered=RECOVERED, modules=None):
    manifest = json.loads((recovered / 'manifest.json').read_text())
    rows = []
    for module in manifest['ptx_modules']:
        if modules and module['file'] not in modules: continue
        data = (recovered / module['file']).read_bytes()
        if digest(data) != module['sha256']: raise ValueError('PTX source hash mismatch')
        text = module_text(recovered, module['file'])
        for number, (symbol, start, end) in enumerate(entry_spans(text)):
            body = text[start:end]
            row = {'module': module['file'], 'entry_index': number, 'symbol': symbol,
                   'signature': subprocess.check_output(['c++filt', symbol], text=True).strip(),
                   'source_sha256': digest(data), 'entry_sha256': digest(body.encode()),
                   'mma_instructions': len(re.findall(r'^mma\.', body, re.M)),
                   'barrier_instructions': len(re.findall(r'^(?:mbarrier|bar\.)', body, re.M)),
                   'grid_dependency_instructions': len(re.findall(r'^griddepcontrol\.', body, re.M)),
                   'kernel_executed': False, 'correctness_validated': False}
            rows.append(row)
    expected = [e for e in manifest['kernel_entries'] if not modules or e['module'] in modules]
    if len(rows) != len(expected): raise ValueError('entry count drift')
    return rows


def worker(args):
    from driver_probe import Driver
    d = None
    try:
        d = Driver(args.zluda)
        _, seconds = d.module(args.input.read_bytes(), args.symbol)
        args.worker_receipt.write_text(json.dumps({'translated_and_loaded': True,
            'device': d.name, 'load_seconds': seconds, 'kernel_executed': False}) + '\n')
    finally:
        if d: d.close()


def archive_cache(directory):
    rows = []
    for file in directory.rglob('*.db'):
        with sqlite3.connect(file.resolve().as_uri() + '?mode=ro', uri=True) as db:
            names = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
            if 'modules' not in names: continue
            for ident, key, compiler, version, device, binary in db.execute(
                    'select id,hash,compiler_version,zluda_version,device,binary from modules'):
                if binary[:6] != b'\x7fELF\x02\x01' or struct.unpack_from('<H', binary, 18)[0] != 224:
                    raise ValueError('translated cache payload is not ELF64 AMDGPU')
                target = directory / f'{ident:03d}.hsaco'; target.write_bytes(binary)
                rows.append({'file': str(target), 'sha256': digest(binary), 'bytes': len(binary),
                             'cache_key': key, 'compiler': compiler, 'zluda_commit': version,
                             'device': device, 'elf_machine': 224})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--translate', action='store_true')
    ap.add_argument('--lower-tf32', action='store_true', help='Explicitly replace TF32 MMA with warp shuffles and serial FP32 FMA')
    ap.add_argument('--lower-mxf', action='store_true', help='Explicitly decode and compute supported block-scaled MX MMA')
    ap.add_argument('--lower-f16', action='store_true', help='Explicitly replace FP16 m16n8k16 MMA with warp gathers and FP32 FMA')
    ap.add_argument('--lower-ldmatrix', action='store_true', help='Explicitly implement missing x2-transposed shared matrix loads')
    ap.add_argument('--modules', nargs='*', help='Default: all recovered modules')
    ap.add_argument('--recovered', type=Path, default=RECOVERED)
    ap.add_argument('--symbol-filter', help='Regex selecting mangled or demangled kernel names')
    ap.add_argument('--failed-from', type=Path, help='Retry only failed symbols in a prior receipt')
    ap.add_argument('--timeout', type=int, default=45)
    ap.add_argument('--zluda', type=Path, default=Path('/tmp/mc-ptx-translation-XhgeSG/zluda/libcuda.so'))
    ap.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--input', type=Path, help=argparse.SUPPRESS)
    ap.add_argument('--symbol', help=argparse.SUPPRESS)
    ap.add_argument('--worker-receipt', type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker: return worker(args)
    if not args.out: ap.error('--out is required')
    args.out = args.out.resolve(); args.out.mkdir(parents=True, exist_ok=False)
    rows = inventory(args.recovered, args.modules)
    if args.modules: rows = [r for r in rows if r['module'] in args.modules]
    if args.symbol_filter: rows = [r for r in rows if re.search(args.symbol_filter, r['signature']) or re.search(args.symbol_filter, r['symbol'])]
    if args.failed_from:
        failed = {r['symbol'] for r in json.loads(args.failed_from.read_text())['entries'] if r['translation'] == 'failed'}
        rows = [r for r in rows if r['symbol'] in failed]
    report = {'scope': 'Entry translation/load only; original instructions unchanged; no execution or engine compatibility claim',
              'source_sha256': digest(Path(__file__).read_bytes()), 'entries': rows}
    if args.lower_tf32:
        from lower_tf32 import lower
        report['scope'] = 'Entry translation/load only with explicit TF32 lowering; no execution or native MMA rounding parity claim'
        report['transformer_sha256'] = digest(Path(__file__).with_name('lower_tf32.py').read_bytes())
    if args.lower_mxf:
        from lower_mxf import lower as lower_mxf
        report['scope'] = 'Entry translation/load with explicit scalar instruction lowering; no execution or native MMA rounding parity claim'
        report['mxf_transformer_sha256'] = digest(Path(__file__).with_name('lower_mxf.py').read_bytes())
    if args.lower_f16:
        from lower_f16 import lower as lower_f16
        report['scope'] = 'Entry translation/load with explicit scalar instruction lowering; no execution or native MMA rounding parity claim'
        report['f16_transformer_sha256'] = digest(Path(__file__).with_name('lower_f16.py').read_bytes())
    if args.lower_ldmatrix:
        from lower_ldmatrix import lower as lower_ldmatrix
        report['scope'] = 'Entry translation/load with explicit x2-transposed shared loads; no whole-kernel execution claim'
        report['ldmatrix_transformer_sha256'] = digest(Path(__file__).with_name('lower_ldmatrix.py').read_bytes())
    if args.failed_from: report['prior_failure_receipt_sha256'] = digest(args.failed_from.read_bytes())
    if args.translate: report['zluda_sha256'] = digest(args.zluda.read_bytes())
    cached_module, cached_text, cached_spans = None, None, None
    for row in rows:
        name = f"{row['module'][:-4]}-{row['entry_index']:02d}"
        case = args.out / name; case.mkdir()
        if cached_module != row['module']:
            cached_module = row['module']
            cached_text = module_text(args.recovered, cached_module)
            cached_spans = entry_spans(cached_text)
        isolated = isolate_module(cached_text, row['symbol'], cached_spans)
        row['original_isolated_sha256'] = digest(isolated.encode())
        replacements = 0
        if args.lower_tf32: isolated, replacements = lower(isolated)
        mxf_replacements = 0
        if args.lower_mxf: isolated, mxf_replacements = lower_mxf(isolated)
        f16_replacements = 0
        if args.lower_f16: isolated, f16_replacements = lower_f16(isolated)
        ldmatrix_replacements = 0
        if args.lower_ldmatrix: isolated, ldmatrix_replacements = lower_ldmatrix(isolated)
        source = case / 'entry.ptx'; source.write_text(isolated)
        row['isolated_sha256'] = digest(isolated.encode())
        row['instructions_changed'] = replacements + mxf_replacements + f16_replacements + ldmatrix_replacements > 0
        row['tf32_instructions_lowered'] = replacements
        row['mxf_instructions_lowered'] = mxf_replacements
        row['f16_instructions_lowered'] = f16_replacements
        row['ldmatrix_instructions_lowered'] = ldmatrix_replacements
        row['translation'] = 'not_attempted'
        if args.translate:
            env = dict(os.environ, XDG_CACHE_HOME=str(case / 'cache'))
            cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', '--zluda', str(args.zluda),
                   '--input', str(source), '--symbol', row['symbol'], '--worker-receipt', str(case / 'load.json')]
            with (case / 'stdout.log').open('w') as stdout, (case / 'stderr.log').open('w') as stderr:
                child = subprocess.Popen(cmd, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
                try: code = child.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL); child.wait(); code = 'timeout'
            row['command'], row['returncode'] = cmd, code
            row['translation'] = 'loaded' if code == 0 else 'failed'
            if code == 0:
                row['load'] = json.loads((case / 'load.json').read_text())
                row['amd_objects'] = archive_cache(case / 'cache')
            else: row['failure_tail'] = (case / 'stderr.log').read_text(errors='replace')[-3000:]
            print(json.dumps({'entry': name, 'translation': row['translation'], 'returncode': code}), flush=True)
        (args.out / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n')
    counts = {state: sum(r['translation'] == state for r in rows) for state in ('loaded', 'failed', 'not_attempted')}
    report['counts'] = counts
    (args.out / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(counts))


if __name__ == '__main__': main()
