#!/usr/bin/env python3
"""Select DF16 for downloaded DFlash models; never restart resident services."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.dflash.modes import configure


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runtime', required=True, type=Path)
    ap.add_argument('--info', type=Path, default=ROOT/'build/rebased-gpu/bin/rad-info')
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    runtime = args.runtime.resolve()
    relative = runtime.relative_to(ROOT)
    manifest = json.loads((runtime/'bundle-manifest.json').read_text())
    for name, expected in manifest['sha256'].items():
        with (runtime/name).open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == expected, name
    paths = sorted((ROOT/'deploy/llama-swap/profiles').glob('*.json'))
    paths += sorted((ROOT/'build/llama-swap/modes').glob('**/*.json'))
    metadata, updates, skipped = {}, {}, []
    for path in paths:
        profile = json.loads(path.read_text())
        if profile.get('kind') != 'radiance':
            continue
        command = profile['command']
        if '--model' not in command:
            continue
        model = Path(command[command.index('--model')+1].replace('{root}', str(ROOT)))
        if not profile.get('enabled', True) or not model.is_file():
            skipped.append({'path': str(path.relative_to(ROOT)), 'reason': 'disabled or archive absent'})
            continue
        if str(model) not in metadata:
            meta = subprocess.check_output([str(args.info), '--meta', str(model)], text=True)
            metadata[str(model)] = meta
        meta = metadata[str(model)]
        if not re.search(r'draft\.architectures\s+.*DFlash', meta):
            skipped.append({'path': str(path.relative_to(ROOT)), 'reason': 'no embedded DFlash drafter'})
            continue
        plugin = 'muse_glimmer' if re.search(r'general\.architecture\s+muse-glimmer', meta) else 'qwen35_fp8'
        if plugin == 'qwen35_fp8' and not re.search(r'(Qwen3_5|general\.architecture\s+qwen35)', meta):
            raise ValueError('unqualified architecture: '+str(model))
        if not (runtime/'radiance_home/architectures'/f'{plugin}.so').is_file():
            raise FileNotFoundError(plugin)
        profile['command'] = configure(command, 'df16')
        profile['command'][0] = '{root}/'+str(relative/'bin/radiance')
        if '--kernels' not in profile['command']:
            profile['command'] += ['--kernels', 'libr4d,spechub,libref']
        profile.setdefault('environment', {})['RADIANCE_HOME'] = '{root}/'+str(relative/'radiance_home')
        updates[path] = json.dumps(profile, indent=2)+'\n'
    conf = ROOT/'deploy/swift-abliterated.conf'
    value = conf.read_text()
    for key, replacement in [('DRAFT_MODE', 'df16'), ('RADIANCE_BUILD', str(relative))]:
        value = re.sub(r'^'+key+r'=.*$', key+'='+replacement, value, flags=re.M)
    updates[conf] = value
    report = {'mode': 'df16', 'runtime': str(relative), 'profiles': [str(p.relative_to(ROOT)) for p in updates],
              'skipped': skipped, 'models': list(metadata), 'restarts': False}
    print(json.dumps(report, indent=2))
    if args.check:
        return
    receipt = ROOT/'results/dflash-default'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    receipt.mkdir(parents=True)
    for path, content in updates.items():
        for label, data in [('before', path.read_text()), ('after', content)]:
            dest = receipt/label/path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(data)
        staged = path.with_suffix(path.suffix+'.decode-tmp')
        staged.write_text(content)
        staged.replace(path)
    (receipt/'selection.json').write_text(json.dumps(report, indent=2)+'\n')
    (receipt/'model-metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    (receipt/'bundle-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print('Saved '+str(receipt.relative_to(ROOT)))


if __name__ == '__main__':
    main()
