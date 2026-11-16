#!/usr/bin/env python3
"""Save a Swift decode preset for the next backend load; never restart services.

The preset's options go into radiance.conf's [model:radiance-swift] section, which every Swift
launch reads (radiance manager's workers and the standalone launcher alike), and DRAFT_MODE into
deploy/swift-abliterated.conf for the standalone launcher. Every launch runs build/bin/radiance
(AGENTS.md), so there is no runtime bundle to choose.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.dflash.modes import MODES, flags

SECTION = 'model:radiance-swift'


def set_options(text, section, options):
    """`text` (an INI file) with each key = value set inside [section], comments kept: an existing
    line is rewritten in place, a missing key is added at the end of the section."""
    lines = text.splitlines(keepends=True)
    start = next((i for i, l in enumerate(lines) if l.strip() == f'[{section}]'), None)
    if start is None:
        raise ValueError(f'radiance.conf has no [{section}]')
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith('[')), len(lines))
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1
    pending = dict(options)
    for i in range(start + 1, end):
        m = re.match(r'^(\s*)([A-Za-z0-9-]+)(\s*=\s*)(\S+)(.*)$', lines[i].rstrip('\n'))
        if m and m.group(2) in pending:
            lines[i] = m.group(1) + m.group(2) + m.group(3) + pending.pop(m.group(2)) + m.group(5) + '\n'
    added = [f'{k} = {v}\n' for k, v in pending.items()]
    return ''.join(lines[:end] + added + lines[end:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=MODES)
    ap.add_argument('--check', action='store_true', help='print plan without writing')
    args = ap.parse_args()

    f = flags(args.mode)
    options = {f[i][2:]: f[i + 1] for i in range(0, len(f), 2)}
    settings = ROOT / 'radiance.conf'
    standalone = ROOT / 'deploy/swift-abliterated.conf'
    updates = {settings: set_options(settings.read_text(), SECTION, options)}
    text = standalone.read_text()
    line = 'DRAFT_MODE=' + args.mode
    text = re.sub(r'^DRAFT_MODE=.*$', line, text, flags=re.M) if re.search(r'^DRAFT_MODE=', text, re.M) else text + line + '\n'
    updates[standalone] = text

    print(json.dumps({'mode': args.mode, 'options': options,
                      'paths': [str(p.relative_to(ROOT)) for p in updates],
                      'effect': 'next backend load; no process restart'}, indent=2))
    if args.check:
        return
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    receipt = ROOT / 'results/swift-decode-default' / stamp
    receipt.mkdir(parents=True)
    for path, content in updates.items():
        for label, value in [('before', path.read_text()), ('after', content)]:
            dest = receipt / label / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(value)
        staged = path.with_suffix(path.suffix + '.decode-tmp')
        staged.write_text(content)
        staged.replace(path)
    (receipt / 'selection.json').write_text(json.dumps({'mode': args.mode, 'options': options,
                                                        'restarts': False}, indent=2) + '\n')
    print('Saved selection and before/after receipts: ' + str(receipt.relative_to(ROOT)))


if __name__ == '__main__':
    main()
