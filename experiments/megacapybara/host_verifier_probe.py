#!/usr/bin/env python3
"""Run whitelisted original MC host bodies in a bounded CPU-only slice harness."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from host_parity_audit import checked_image, read_address, SYMBOLS


ROOT = Path(__file__).resolve().parents[2]
FUNCTIONS = {name: SYMBOLS[name] for name in
             ('constructor', 'distribution', 'draw', 'sample_top', 'speculative', 'block_verify', 'rrs')}
FUNCTIONS['mt_refresh'] = '_ZNSt23mersenne_twister_engineImLm64ELm312ELm156ELm31ELm13043109905998158313ELm29ELm6148914691236517205ELm17ELm8202884508482404352ELm37ELm18444473444759240704ELm43ELm6364136223846793005EE11_M_gen_randEv'
# Addresses whose original code is NOT copied: explicit local support trampolines.
SUPPORT = {0x2e1c0: 'memset', 0x2e2d0: 'exp', 0x2ec80: 'memmove',
           0x2f2c0: 'memcpy',
           0x2edd0: 'stack_fail', 0x518ac0: 'delete_sized', 0x51a750: 'new_bytes',
           0x8f0e7: 'length_error', 0x5942f0: 'unsupported_random_device',
           0x5948b0: 'unsupported_random_device', 0x594870: 'unsupported_random_device'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(engine, header):
    data = checked_image(engine)
    raw = subprocess.check_output(['nm', '-S', '--defined-only', str(engine)], text=True)
    found = {}
    for line in raw.splitlines():
        m = re.fullmatch(r'([0-9a-f]+) ([0-9a-f]+) [tTW] (\S+)', line)
        if m:
            for label, name in FUNCTIONS.items():
                if m[3] == name:
                    if label in found:
                        raise ValueError('duplicate exact function')
                    found[label] = (int(m[1], 16), int(m[2], 16))
    if found.keys() != FUNCTIONS.keys():
        raise ValueError('missing whitelisted original function')
    starts = {a for a, _ in found.values()}
    pages = set()
    chunks = []
    report = {'functions': {}, 'readonly_pages': [],
              'support_substitutions': {hex(k): v for k, v in SUPPORT.items()}}
    for name, (address, size) in found.items():
        body = read_address(data, address, size)
        assembly = subprocess.check_output(['objdump', '-d', '-C', '--no-show-raw-insn',
                         f'--start-address={address:#x}', f'--stop-address={address+size:#x}',
                         str(engine)], text=True)
        # All RIP-relative references in these bodies must be readonly .rodata.
        for line in assembly.splitlines():
            if '(%rip)' in line:
                m = re.search(r'# ([0-9a-f]+) ', line)
                if not m:
                    raise ValueError('unresolved RIP reference')
                ref = int(m[1], 16)
                if not 0x5ff000 <= ref < 0x648000:
                    raise ValueError(f'unreviewed RIP reference {ref:#x}')
                pages.add(ref & ~4095)
        for m in re.finditer(r'\bcall\s+([0-9a-f]+) <', assembly):
            if int(m[1], 16) not in starts | SUPPORT.keys():
                raise ValueError(f'unreviewed call target {m[1]}')
        if re.search(r'\b(?:call|jmp)\s+\*', assembly):
            raise ValueError('indirect control transfer in original slice')
        chunks.append((name, address, body, True))
        report['functions'][name] = {'address': hex(address), 'size': size,
                                     'sha256': hashlib.sha256(body).hexdigest()}
    for address in sorted(pages):
        body = read_address(data, address, 4096)
        chunks.append((f'data_{address:x}', address, body, False))
        report['readonly_pages'].append({'address': hex(address),
                                         'sha256': hashlib.sha256(body).hexdigest()})
    lines = ['// Derived from MegaCapybara 1.38. MIT license: recovered-v1.38/LICENSE.MegaCapybara.txt.',
             '// Generated whitelist only; no ELF loader or startup constructors.',
             '#pragma once', '#include <cstddef>', '#include <cstdint>', 'namespace mc_host {']
    for name, address, body, code in chunks:
        lines.append(f'inline constexpr unsigned char {name}_bytes[] = {{')
        lines.extend(','.join(f'0x{b:02x}' for b in body[i:i+24])+',' for i in range(0, len(body), 24))
        lines.append('};')
        if code:
            lines.append(f'inline constexpr std::size_t {name}_address = {address:#x};')
    lines.extend(['struct Slice {std::size_t address, size; const unsigned char* bytes; bool executable;};',
                  'inline constexpr Slice slices[] = {'])
    for name, address, body, code in chunks:
        lines.append(f'{{{address:#x},sizeof({name}_bytes),{name}_bytes,{str(code).lower()}}},')
    lines.extend(['};', '}'])
    header.write_text('\n'.join(lines) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, default=ROOT / 'build/megacapybara-release/unpacked-v1.38/MegaCapybara/megacapybara')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--library',action='store_true',help='Also build the explicit-word original RRS oracle bridge')
    args = parser.parse_args()
    checked_image(args.engine)
    args.out.mkdir(parents=True, exist_ok=False)
    build = ROOT / 'build/megacapybara-host-oracle' / args.out.name
    build.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).with_name('host_verifier_probe.cpp')
    header = build / 'host_slices.hpp'
    report = {'passed': False, 'scope': 'Original CPU function bodies with audited object view and local runtime support; no engine or CUDA startup',
              'engine_sha256': digest(args.engine), 'source_sha256': {
                  str(p): digest(p) for p in (Path(__file__), source,
                      Path(__file__).with_name('host_parity_audit.py'),
                      Path(__file__).with_name('extract_binary.py'))}}
    try:
        report.update(extract(args.engine, header))
        report['generated_header_sha256'] = digest(header)
        executable = build / 'host_verifier_probe'
        command = ['c++', '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror',
                   '-ffp-contract=off', '-I'+str(build), str(source), '-o', str(executable)]
        report['compile_command'] = command
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        (args.out/'build.stdout').write_text(result.stdout)
        (args.out/'build.stderr').write_text(result.stderr)
        result.check_returncode()
        report['executable_sha256'] = digest(executable)
        result = subprocess.run([str(executable)], capture_output=True, text=True, timeout=120)
        (args.out/'probe.stdout').write_text(result.stdout)
        (args.out/'probe.stderr').write_text(result.stderr)
        report['returncode'] = result.returncode
        result.check_returncode()
        report['checks'] = json.loads(result.stdout)
        report['passed'] = report['checks']['passed']
        if args.library:
            library=build/'host_rrs_oracle.so'
            command=['c++','-std=c++20','-O2','-fPIC','-shared','-ffp-contract=off',
                     '-DMC_HOST_LIBRARY=1','-I'+str(build),str(source),'-o',str(library)]
            report['library_compile_command']=command
            result=subprocess.run(command,capture_output=True,text=True,timeout=120)
            (args.out/'library.stdout').write_text(result.stdout)
            (args.out/'library.stderr').write_text(result.stderr)
            result.check_returncode()
            report['library']=str(library);report['library_sha256']=digest(library)
    finally:
        (args.out/'receipt.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'passed': report['passed'], 'receipt': str(args.out/'receipt.json'),
                      'checks': report['checks']}))


if __name__ == '__main__':
    main()
