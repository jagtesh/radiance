#!/usr/bin/env python3
"""Save a Swift decode preset for the next backend load; never restart services."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.dflash.modes import MODES, configure, flags


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=MODES)
    ap.add_argument('--runtime', help='matched bundle directory, relative to repository')
    ap.add_argument('--check', action='store_true', help='print plan without writing')
    args = ap.parse_args()
    conf = ROOT/'deploy/swift-abliterated.conf'
    text = conf.read_text()
    match = re.search(r'^RADIANCE_BUILD=(.+)$', text, re.M)
    runtime = (ROOT/(args.runtime or (match.group(1) if match else
                        'build/releases/swift-df16-abi37-20261109'))).resolve()
    relative = runtime.relative_to(ROOT)
    for name in ('bin/radiance', 'radiance_home/architectures/qwen35_fp8.so',
                 'radiance_home/kernels/libr4d.so', 'radiance_home/kernels/spechub.so',
                 'radiance_home/kernels/libref.so'):
        if not (runtime/name).is_file():
            raise FileNotFoundError(runtime/name)
    profiles = sorted((ROOT/'deploy/llama-swap/profiles').glob('radiance-swift*.json'))
    profiles += sorted((ROOT/'build/llama-swap/modes').glob('**/radiance-swift.json'))
    updates = {}
    for path in profiles:
        j = json.loads(path.read_text())
        if j.get('id') != 'radiance-swift':
            raise ValueError('unexpected profile: '+str(path))
        j['command'] = configure(j['command'], args.mode)
        j['command'][0] = '{root}/'+str(relative/'bin/radiance')
        j.setdefault('environment', {})['RADIANCE_HOME'] = '{root}/'+str(relative/'radiance_home')
        updates[path] = json.dumps(j, indent=2)+'\n'
    for key, value in [('DRAFT_MODE', args.mode), ('RADIANCE_BUILD', str(relative))]:
        line = key+'='+value
        pattern = r'^'+key+r'=.*$'
        text = re.sub(pattern, line, text, flags=re.M) if re.search(pattern, text, re.M) else text+line+'\n'
    updates[conf] = text
    print(json.dumps({'mode':args.mode, 'runtime':str(relative), 'flags':flags(args.mode),
                      'paths':[str(p.relative_to(ROOT)) for p in updates],
                      'effect':'next backend load; no process restart'}, indent=2))
    if args.check:
        return
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    receipt = ROOT/'results/swift-decode-default'/stamp
    receipt.mkdir(parents=True)
    for path, content in updates.items():
        for label, value in [('before', path.read_text()), ('after', content)]:
            dest = receipt/label/path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(value)
        staged = path.with_suffix(path.suffix+'.decode-tmp')
        staged.write_text(content)
        staged.replace(path)
    (receipt/'selection.json').write_text(json.dumps({'mode':args.mode, 'runtime':str(relative),
        'flags':flags(args.mode), 'restarts':False}, indent=2)+'\n')
    print('Saved selection and before/after receipts: '+str(receipt.relative_to(ROOT)))


if __name__ == '__main__':
    main()
