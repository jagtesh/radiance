#!/usr/bin/env python3
"""Build the configured upstream branch plus our reviewed patch; never restart services."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'deploy/llama-swap/build.json')
    parser.add_argument('--refresh', action='store_true', help='resolve the configured upstream branch again')
    parser.add_argument('--check', action='store_true', help='check source and patch without compiling')
    parser.add_argument('--install', action='store_true', help='atomically install after tests; never signal the running process')
    args = parser.parse_args()
    if args.check and args.install:
        parser.error('--check and --install cannot be combined')
    cfg = json.loads(args.config.read_text())
    stage = ROOT / cfg['stage_dir']
    stage.mkdir(parents=True, exist_ok=True)
    if args.refresh:
        ref = json.loads(fetch(f"https://api.github.com/repos/{cfg['repository']}/commits/{cfg['ref']}"))
        cfg['revision'] = ref['sha']
        cfg['source_url'] = f"https://codeload.github.com/{cfg['repository']}/tar.gz/{ref['sha']}"
        payload = fetch(cfg['source_url'])
        cfg['source_sha256'] = hashlib.sha256(payload).hexdigest()
        (stage / (cfg['revision'] + '.tar.gz')).write_bytes(payload)
    archive = stage / (cfg['revision'] + '.tar.gz')
    if not archive.exists():
        archive.write_bytes(fetch(cfg['source_url']))
    if digest(archive) != cfg['source_sha256']:
        raise ValueError('Upstream source archive digest mismatch')
    patch = ROOT / cfg['patch']
    if digest(patch) != cfg['patch_sha256']:
        raise ValueError('Reviewed discovery patch digest mismatch')
    source = stage / (cfg['revision'][:12] + '-' + cfg['patch_sha256'][:12])
    # A complete source fingerprint keeps incremental builds from silently
    # accepting edits to the source that the configured patch does not contain.
    stamp = source / '.reviewed-source.json'
    if not source.exists():
        with tempfile.TemporaryDirectory(dir=stage, prefix='prepare-') as temporary:
            prepared = Path(temporary) / 'source'
            prepared.mkdir()
            with tarfile.open(archive) as bundle:
                prefix = bundle.getmembers()[0].name.split('/')[0] + '/'
                for member in bundle.getmembers():
                    if member.name.startswith(prefix) and member.name != prefix:
                        member.name = member.name[len(prefix):]
                        bundle.extract(member, prepared, filter='data')
            # A stage inside this repository must not inherit the outer Git
            # prefix: git-format patches can otherwise be silently skipped.
            patch_env = {**os.environ, 'GIT_CEILING_DIRECTORIES': str(prepared.parent)}
            subprocess.run(['git', 'apply', '--check', str(patch)], cwd=prepared, env=patch_env, check=True)
            subprocess.run(['git', 'apply', str(patch)], cwd=prepared, env=patch_env, check=True)
            files = {str(p.relative_to(prepared)): digest(p) for p in prepared.rglob('*') if p.is_file()}
            (prepared / stamp.name).write_text(json.dumps(files, indent=2) + '\n')
            prepared.rename(source)
    expected = json.loads(stamp.read_text())
    for name, checksum in expected.items():
        if digest(source / name) != checksum:
            raise ValueError(f'Staged source differs from reviewed patch: {name}')
    for p in source.rglob('*.go'):
        name = str(p.relative_to(source))
        if 'node_modules' in p.parts or name.startswith('internal/mcptools/sourcecode/_src/'):
            continue
        if name not in expected:
            raise ValueError(f'Unreviewed Go source in staged tree: {name}')
    # Record a refreshed branch only after the patch applies and verifies.
    if args.refresh:
        args.config.write_text(json.dumps(cfg, indent=2) + '\n')
    if args.check:
        print(json.dumps({'revision': cfg['revision'], 'source': str(source), 'services_changed': False}, indent=2))
        return
    env = os.environ.copy()
    env.update({'GOTOOLCHAIN': cfg['go_toolchain'], 'GOMAXPROCS': str(cfg['jobs']),
                'GOFLAGS': '-p=' + str(cfg['package_jobs'])})
    subprocess.run(['npm', 'ci', '--no-audit', '--no-fund'], cwd=source / 'ui', env=env, check=True)
    subprocess.run(['npm', 'run', 'build'], cwd=source / 'ui', env=env, check=True)
    # Upstream's embed_src target uses git ls-files, which is unavailable in
    # release source archives. Copy exactly the reviewed source file set instead.
    embedded = source / 'internal/mcptools/sourcecode/_src'
    for name in expected:
        p = Path(name)
        if (p.suffix == '.go' and not name.endswith('_test.go')) or (
            name.startswith('ui/') and p.suffix in ('.ts', '.svelte') and not name.endswith('.test.ts')
        ):
            target = embedded / p
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / p, target)
    for target in cfg['test_targets']:
        subprocess.run(['make', target], cwd=source, env=env, check=True)
    binary = stage / 'llama-swap.next'
    date = datetime.datetime.now(datetime.timezone.utc).isoformat()
    version = 'main+' + cfg['revision'][:7] + '+' + cfg.get('version_suffix', 'radiance')
    subprocess.run(['go', 'build', '-trimpath', '-tags', 'embed_ui,embed_src',
                    '-ldflags', f'-X main.commit={cfg["revision"]} -X main.version={version} -X main.date={date}',
                    '-o', str(binary), '.'], cwd=source, env=env, check=True)
    subprocess.run([str(binary), '-config', str(ROOT / cfg['router_config']), '-validate'], check=True)
    receipt = {'revision': cfg['revision'], 'patch_sha256': cfg['patch_sha256'],
               'binary_sha256': digest(binary), 'source': str(source.relative_to(ROOT)),
               'tests': cfg['test_targets'], 'version': version, 'built_at': date, 'installed': args.install,
               'services_restarted': False}
    if args.install:
        installed = ROOT / cfg['install_path']
        if installed.exists():
            rollback = stage / ('rollback-' + digest(installed)[:16])
            if not rollback.exists():
                shutil.copy2(installed, rollback)
            receipt['rollback'] = str(rollback.relative_to(ROOT))
        installed.parent.mkdir(parents=True, exist_ok=True)
        replacement = installed.with_suffix('.next')
        shutil.copy2(binary, replacement)
        replacement.chmod(0o755)
        os.replace(replacement, installed)  # the running executable's inode survives
    (stage / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
