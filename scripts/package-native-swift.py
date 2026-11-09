#!/usr/bin/env python3
"""Freeze a native Swift build and production profile; never start services."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.dflash.modes import DEFAULT_MODE, MODES, configure


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build', type=Path, default=ROOT / 'build/native-main')
    ap.add_argument('--release', type=Path, required=True)
    ap.add_argument('--draft-mode', choices=MODES, default=DEFAULT_MODE)
    ap.add_argument('--architecture', action='append', default=[],
                    help='additional architecture plugin to freeze with the matched build')
    args = ap.parse_args()
    build, release = args.build.resolve(), args.release.resolve()
    relative = release.relative_to(ROOT)
    files = [Path('bin/radiance'), Path('radiance_home/architectures/qwen35_fp8.so')]
    files += [Path('radiance_home/architectures') / (name + '.so') for name in args.architecture]
    files += [Path('radiance_home/kernels') / (name + '.so')
              for name in ('libr4d', 'spechub', 'libref')]
    files += [p.relative_to(build) for p in (build / 'radiance_home').glob('*.rkb')]
    files += [p.relative_to(build) for p in (build / 'radiance_home/vectors').glob('*') if p.is_file()]
    for path in files:
        if not (build / path).is_file():
            raise FileNotFoundError(build / path)
    release.mkdir(parents=True, exist_ok=False)
    for path in files:
        (release / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(build / path, release / path)
    profile = json.loads((ROOT / 'deploy/llama-swap/profiles/radiance-swift-with-critic.json').read_text())
    profile['command'][0] = '{root}/' + str(relative / 'bin/radiance')
    profile['command'] = configure(profile['command'], args.draft_mode)
    profile['environment'] = {'RADIANCE_HOME': '{root}/' + str(relative / 'radiance_home')}
    (release / 'profile.json').write_text(json.dumps(profile, indent=2) + '\n')
    hashes = {}
    for path in files + [Path('profile.json')]:
        with (release / path).open('rb') as f:
            hashes[str(path)] = hashlib.file_digest(f, 'sha256').hexdigest()
    manifest = {
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'build': str(build.relative_to(ROOT)),
        'mode': args.draft_mode,
        'note': 'Matched native engine and plugins; explicit Swift decode preset',
        'sha256': hashes,
    }
    (release / 'bundle-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(release)


if __name__ == '__main__':
    main()
