#!/usr/bin/env python3
"""Static MC 1.38 host-parity evidence. Never loads or executes the engine."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

from extract_binary import ENGINE_SHA256, sections


# Exact mangled names avoid confusing constructors, cold clones and lambdas.
SYMBOLS = {
    'constructor': '_ZN12megacapybara7SamplerC1ERKNS_14SamplingParamsE',
    'distribution': '_ZNK12megacapybara7Sampler12distributionEPKfiRSt6vectorIdSaIdEE',
    'draw': '_ZN12megacapybara7Sampler4drawEPKfPKii',
    'sample_top': '_ZN12megacapybara7Sampler10sample_topEPKfPKii',
    'sample': '_ZN12megacapybara7Sampler6sampleERSt6vectorIfSaIfEERKSt13unordered_setIiSt4hashIiESt8equal_toIiESaIiEE',
    'speculative': '_ZN12megacapybara7Sampler11speculativeEPKfPKiiiS2_S4_i',
    'rrs': '_ZN12megacapybara7Sampler3rrsEPKfPKiiS4_iPKdS4_iPii',
    'block_verify': '_ZN12megacapybara7Sampler12block_verifyEPKPKfPKPKiS6_iS6_S2_S6_iPi',
    'round': '_ZN12megacapybara6Engine5roundERSt6vectorIPNS0_4ConvESaIS3_EEb',
    'round_forest': '_ZN12megacapybara6Engine12round_forestERSt6vectorIPNS0_4ConvESaIS3_EE',
}
CONSTANTS = {0x5ff01c: ('f', 1.0), 0x646bc8: ('d', 1.0),
             0x646e18: ('d', float.fromhex('0x1.fffffffffffffp-1')),
             0x646e20: ('d', 2.0**-64)}


def checked_image(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ENGINE_SHA256:
        raise ValueError('unreviewed binary: requires the pinned MC Linux v1.38 hash')
    return data


def read_address(data, address, size):
    for row in sections(data).values():
        # Allocated, file-backed sections only; .bss has no bytes to read.
        if row[1] != 8 and row[2] & 2 and row[3] <= address and address + size <= row[3] + row[5]:
            start = row[4] + address - row[3]
            return data[start:start + size]
    raise ValueError(f'address range is not file-backed: {address:#x} + {size}')


def symbol_ranges(nm_text):
    found = {}
    names = {name: label for label, name in SYMBOLS.items()}
    for line in nm_text.splitlines():
        match = re.fullmatch(r'([0-9a-fA-F]+) ([0-9a-fA-F]+) [tT] (\S+)', line)
        if match and match[3] in names:
            label = names[match[3]]
            if label in found:
                raise ValueError(f'duplicate exact symbol: {label}')
            found[label] = (int(match[1], 16), int(match[2], 16))
    if set(found) != set(SYMBOLS):
        raise ValueError(f'missing exact symbols: {sorted(set(SYMBOLS) - set(found))}')
    return found


def direct_calls(assembly):
    # objdump --no-show-raw-insn; exclude jumps and indirect calls explicitly.
    calls = []
    for line in assembly.splitlines():
        match = re.fullmatch(r'\s*([0-9a-fA-F]+):\s+callq?\s+([0-9a-fA-F]+) <(.+)>\s*', line)
        if match:
            calls.append({'site': hex(int(match[1], 16)),
                          'target': hex(int(match[2], 16)), 'symbol': match[3]})
    return calls


def audit(engine, out):
    data = checked_image(engine)  # Fail before running even an inspection tool.
    ranges = symbol_ranges(subprocess.check_output(
        ['nm', '-S', '--defined-only', str(engine)], text=True))
    constants = []
    for address, (kind, expected) in CONSTANTS.items():
        raw = read_address(data, address, struct.calcsize('<' + kind))
        value, = struct.unpack('<' + kind, raw)
        if value != expected:
            raise ValueError(f'unexpected constant at {address:#x}')
        constants.append({'address': hex(address), 'type': 'f32' if kind == 'f' else 'f64',
                          'bytes': raw.hex(), 'value_hex': value.hex()})
    out.mkdir(parents=True, exist_ok=False)
    report = {'engine_sha256': ENGINE_SHA256, 'engine': str(engine),
              'audit_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'extractor_source_sha256': hashlib.sha256(
                  Path(__file__).with_name('extract_binary.py').read_bytes()).hexdigest(),
              'engine_executed': False, 'gpu_initialized': False,
              'scope': 'Static function bodies and direct call sites; no dynamic route or parity proof',
              'objdump_version': subprocess.check_output(['objdump', '--version'], text=True).splitlines()[0],
              'constants': constants, 'functions': {}}
    for label, (address, size) in ranges.items():
        command = ['objdump', '-d', '-C', '--no-show-raw-insn',
                   f'--start-address={address:#x}', f'--stop-address={address + size:#x}', str(engine)]
        assembly = subprocess.check_output(command, text=True)
        path = out / (label + '.asm')
        path.write_text(assembly)
        report['functions'][label] = {
            'mangled': SYMBOLS[label], 'address': hex(address), 'size': size,
            'body_sha256': hashlib.sha256(read_address(data, address, size)).hexdigest(),
            'disassembly_file': path.name, 'disassembly_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'command': command, 'direct_calls': direct_calls(assembly)}
    (out / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('engine', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.engine, args.out)
    print(json.dumps({'engine_sha256': report['engine_sha256'],
                      'functions': len(report['functions']), 'engine_executed': False,
                      'receipt': str(args.out / 'receipt.json')}))


if __name__ == '__main__':
    main()
