#!/usr/bin/env python3
"""Reproduce the isolated, pinned new engine. Never replace/restart live binaries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd=ROOT, capture=False):
    return subprocess.run(args, cwd=cwd, check=True, text=True,
                          stdout=subprocess.PIPE if capture else None).stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'deploy/radiance-update/build.json')
    parser.add_argument('--check', action='store_true', help='validate pinned sources; do not build')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    patches = [(ROOT / cfg['feature_patch'], cfg['feature_patch_sha256'])]
    patches += [(ROOT / p['path'], p['sha256']) for p in cfg.get('additional_patches', [])]
    for patch, checksum in patches:
        if hashlib.sha256(patch.read_bytes()).hexdigest() != checksum:
            raise ValueError('Engine patch digest mismatch: ' + str(patch))
    source, build = ROOT / cfg['source_dir'], ROOT / cfg['build_dir']
    if not source.exists():
        if args.check: raise ValueError('Source worktree not prepared')
        run('git', 'fetch', cfg['upstream_remote'], cfg['upstream_revision'])
        run('git', 'worktree', 'add', '--detach', str(source), cfg['upstream_revision'])
        for patch, _ in patches:
            run('git', 'apply', '--index', str(patch), cwd=source)
        run('git', 'commit', '-m', 'Apply pinned M2XFP4 and reviewed local support to Radiance 1.12', cwd=source)
    if run('git', 'status', '--porcelain', cwd=source, capture=True).strip():
        raise ValueError('Updated engine worktree has uncommitted changes')
    if run('git', 'rev-parse', 'HEAD^{tree}', cwd=source, capture=True).strip() != cfg['source_tree']:
        raise ValueError('Updated engine source tree differs from pinned manifest')
    if args.check:
        print(json.dumps({'version': cfg['version'], 'source': str(source), 'build': str(build),
                          'source_tree': cfg['source_tree'], 'services_changed': False}, indent=2))
        return
    run('cmake', '-S', str(source), '-B', str(build), '-G', 'Ninja', *cfg['cmake_args'])
    targets = cfg.get('build_targets', [])
    run('cmake', '--build', str(build), *(['--target', *targets] if targets else []), '-j' + str(cfg['jobs']))
    test_env = os.environ.copy()
    test_env['RAD_TEST_CPU_BUDGET_SCALE'] = str(cfg.get('test_cpu_budget_scale', 1))
    library_dirs = [str(ROOT / Path(p)) for p in cfg.get('test_library_dirs', [])]
    if library_dirs:
        if test_env.get('LD_LIBRARY_PATH'):
            library_dirs.append(test_env['LD_LIBRARY_PATH'])
        test_env['LD_LIBRARY_PATH'] = os.pathsep.join(library_dirs)
    subprocess.run(['ctest', '--test-dir', str(build), '-L', '^fast$',
                    *(['-R', cfg['test_pattern']] if cfg.get('test_pattern') else []),
                    '-j' + str(cfg.get('test_jobs', 1)), '--output-on-failure',
                    '--no-tests=error'], cwd=ROOT, env=test_env, check=True)
    print('New engine built and host-tested. Running services and existing engine bundle untouched.')


if __name__ == '__main__': main()
