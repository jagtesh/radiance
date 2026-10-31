#!/usr/bin/env python3
"""Build isolated tree components and pinned pre-change serial comparators; no GPU work."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
STOCK_COMMIT = 'ce6875a'
GDN = 'libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip'
ATTN = 'libr4d/r4d_attn_decode_h256_gqa6.hip'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=False)
    build = ROOT / 'build/mcproto-integration/tree-components' / args.out.name
    build.mkdir(parents=True, exist_ok=False)
    stock = build / 'tree-gdn-stock'; stock.mkdir()
    reference = subprocess.check_output(['git', 'rev-parse', STOCK_COMMIT], cwd=ROOT, text=True).strip()
    gdn = subprocess.check_output(['git', 'show', f'{reference}:{GDN}'], cwd=ROOT, text=True)
    marker = '// Non-temporal hint on the state load and store (TH_LOAD_NT / TH_STORE_NT):'
    assert gdn.count(marker) == 1
    (stock / 'stock-kernel.hip').write_text(gdn.split(marker)[0])
    (stock / 'stock-attn.hip').write_bytes(subprocess.check_output(['git', 'show', f'{reference}:{ATTN}'], cwd=ROOT))
    commands = []
    for kind, macro, snapshot in (('gdn', 'MC_GDN_SOURCE', 'stock-kernel.hip'), ('attn', 'MC_ATTN_SOURCE', 'stock-attn.hip')):
        for is_stock in (False, True):
            name = f'mctree-{kind}-' + ('stock' if is_stock else 'probe')
            cmd = ['/opt/rocm/core-10.0/bin/hipcc', '-O3', '-std=c++20', '--offload-arch=gfx1201',
                   '-fPIC', '-shared', '-Iabi', '-Ilibr4d']
            if is_stock: cmd += ['-DMC_TREE_STOCK=1', f'-D{macro}="{stock / snapshot}"']
            cmd += [f'experiments/megacapybara/mcproto/tree_{kind}_probe.hip', '-o', str(build / f'{name}.so')]
            commands.append((name, cmd))

    def compile_one(item):
        name, cmd = item
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        (args.out / f'{name}.stdout').write_text(result.stdout)
        (args.out / f'{name}.stderr').write_text(result.stderr)
        return {'name': name, 'command': cmd, 'returncode': result.returncode}

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(compile_one, commands))
    files = [build / f'{name}.so' for name, _ in commands]
    files += [stock / 'stock-kernel.hip', stock / 'stock-attn.hip', ROOT / GDN, ROOT / ATTN,
              ROOT / 'libr4d/r4d_attn_prefill_h256_gqa6.hip', ROOT / 'libr4d/r4d_gdn_conv_tap.h',
              Path(__file__), Path(__file__).with_name('tree_attn_probe.hip'), Path(__file__).with_name('tree_gdn_probe.hip')]
    report = {'passed': all(r['returncode'] == 0 for r in results), 'build_dir': str(build),
              'reference_commit': reference, 'commands': results,
              'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.exists()}}
    (args.out / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'passed': report['passed'], 'build_dir': str(build)}))
    if not report['passed']: raise SystemExit(1)


if __name__ == '__main__': main()
