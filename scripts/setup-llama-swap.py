#!/usr/bin/env python3
"""Install the pinned upstream llama-swap release; never start, stop or signal a service.

The router is unpatched upstream llama-swap (deploy/llama-swap/README.md, boundary section).
deploy/llama-swap/upstream.json pins the release: version, asset URL and its SHA-256 from the
release's checksums file. This downloads the asset, checks the digest, validates the router
configuration with the new binary, and with --install replaces runtime/llama-swap/llama-swap
atomically (a running router keeps its executable inode). The binary it replaces is kept beside
it as llama-swap.previous-<its version> for rollback. A new binary takes effect at the next
planned `systemctl restart llama-swap`.

    setup-llama-swap.py                   download, verify and validate only
    setup-llama-swap.py --install         ... and install
    setup-llama-swap.py --release v274    pin another release first (reads its checksums file)
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / 'deploy/llama-swap/upstream.json'
REPOSITORY = 'mostlygeek/llama-swap'
INSTALLED = ROOT / 'runtime/llama-swap/llama-swap'


def fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'llama-swap-installer'})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def pin_release(tag):
    number = tag.lstrip('v')
    asset = f'llama-swap_{number}_linux_amd64.tar.gz'
    base = f'https://github.com/{REPOSITORY}/releases/download/{tag}/'
    sums = fetch(base + f'llama-swap_{number}_checksums.txt').decode()
    digest = next((line.split()[0] for line in sums.splitlines() if line.endswith(' ' + asset)), None)
    if digest is None:
        raise SystemExit(f'{asset} is not in the release checksums')
    return {'repository': REPOSITORY, 'version': tag, 'asset': asset, 'url': base + asset, 'sha256': digest}


def version_of(binary):
    result = subprocess.run([str(binary), '-version'], capture_output=True, text=True)
    text = (result.stdout or result.stderr).strip()
    # "version: v273 (30c7d67), built at ..." -> "v273-30c7d67"
    words = text.replace('(', ' ').replace(')', ' ').replace(',', ' ').split()
    return '-'.join(words[1:3]) if len(words) >= 3 else 'unknown'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--release', help='pin this release tag (e.g. v274) in upstream.json first')
    parser.add_argument('--install', action='store_true', help='atomically install; never signals the router')
    parser.add_argument('--config', type=Path, default=ROOT / 'runtime/llama-swap/active.yaml',
                        help='router configuration to validate with the new binary')
    args = parser.parse_args()
    pin = pin_release(args.release) if args.release else json.loads(PIN.read_text())
    payload = fetch(pin['url'])
    if hashlib.sha256(payload).hexdigest() != pin['sha256']:
        raise SystemExit(f"{pin['asset']}: SHA-256 mismatch")
    with tarfile.open(fileobj=io.BytesIO(payload)) as bundle:
        member = bundle.getmember('llama-swap')
        data = bundle.extractfile(member).read()
    INSTALLED.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=INSTALLED.parent, prefix='.llama-swap-') as temporary:
        candidate = Path(temporary) / 'llama-swap'
        candidate.write_bytes(data)
        candidate.chmod(0o755)
        version = version_of(candidate)
        if not version.startswith(pin['version']):
            raise SystemExit(f"{pin['asset']} reports {version}, not {pin['version']}")
        config = args.config if args.config.exists() else ROOT / 'deploy/llama-swap/config.yaml'
        subprocess.run([str(candidate), '-config', str(config), '-validate'], check=True)
        if args.release:
            PIN.write_text(json.dumps(pin, indent=2) + '\n')
        receipt = {'version': version, 'sha256': pin['sha256'], 'validated': str(config), 'installed': False,
                   'services_restarted': False}
        if args.install:
            if INSTALLED.exists():
                previous = INSTALLED.with_name('llama-swap.previous-' + version_of(INSTALLED))
                if not previous.exists():
                    shutil.copy2(INSTALLED, previous)
                receipt['previous'] = str(previous)
            os.replace(candidate, INSTALLED)  # the running router's executable inode survives
            receipt['installed'] = str(INSTALLED)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
