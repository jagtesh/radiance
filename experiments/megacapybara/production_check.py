#!/usr/bin/env python3
"""Authorized production restart and no-flag DFlash2 smoke checks, serialized."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

from diagnostic_window import ready, router_load, service
from edge_batch_window import behavior_checks, run_case
from run import Client, LOCK, ROOT, fixture, idle, sha256, snapshot, write_json

BUILD = ROOT / 'build/dflash2-production'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    os.umask(0o077)
    with LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.out.mkdir(parents=True, exist_ok=False)
        expected = {name: sha256(BUILD / name) for name in (
            'bin/radiance', 'radiance_home/architectures/qwen35_fp8.so',
            'radiance_home/kernels/libr4d.so', 'radiance_home/kernels/libavx.so',
            'radiance_home/kernels/libref.so', 'radiance_home/kernels/spechub.so',
            'radiance_home/quantizers/libquant.so')}
        write_json(args.out / 'artifacts.json', expected)
        for name in ('radiance-swift.json', 'radiance-swift-with-critic.json'):
            profile = json.loads((ROOT / 'deploy/llama-swap/profiles' / name).read_text())
            assert profile['command'][0] == '{root}/build/dflash2-production/bin/radiance'
            assert profile['environment']['RADIANCE_HOME'] == '{root}/build/dflash2-production/radiance_home'
            assert 'RADIANCE_EXP_DFLASH_COUPLE' not in profile['environment']
        live = Client('http://127.0.0.1:18517')
        # Refuse interrupting active production requests before the authorized restart.
        if subprocess.run(['systemctl', 'is-active', '--quiet', 'llama-swap.service']).returncode == 0:
            try:
                idle(live)
            except OSError:
                pass  # Router can be healthy with no resident backend after a failed load.
        receipt = {'no_opt_in_flag': True, 'restarted': False, 'checks_passed': False}
        started = time.time()
        try:
            service('restart', args.out)
            receipt['restarted'] = True
            receipt['router_load'] = router_load()
            ready(live)
            (args.out / 'before').mkdir()
            snapshot(live, args.out / 'before')
            receipt['greedy_behavior'] = behavior_checks(live, args.out / 'greedy-behavior')
            receipt['sampled_behavior'] = behavior_checks(live, args.out / 'sampled-behavior', temperature=1.0)
            for kind, mode, temperature in (('thinking', 'sampled', 1.0), ('code', 'greedy', 0.0)):
                body, _ = fixture(live, kind, 2048, 1024, temperature)
                run_case(live, args.out, f'{kind}-{mode}', body)
            (args.out / 'after').mkdir()
            info, routes = snapshot(live, args.out / 'after')
            assert routes['declared_model']['max_seqs'] == 2
            assert info['engine']['speculation']['depth'] == 7
            graph = json.loads((args.out / 'after/graph.json').read_text())
            selectors = [op for op in graph['ops'] if op['op'] == 'dflash_select_coupled']
            verifiers = [op for op in graph['ops'] if op['op'] == 'dflash_couple_verify']
            assert len(selectors) == 2 and len(verifiers) == 1
            assert any((band.get('device') or {}).get('kernel') == 'spechub_dflash_couple_verify'
                       for band in verifiers[0]['bands'])
            identity = json.loads((args.out / 'after/identity.json').read_text())
            processes = [p for p in identity['resident_processes']
                         if p['mapped_executable_sha256'] == expected['bin/radiance']]
            assert len(processes) == 1
            mapped = {p['path']: p['disk_sha256'] for p in processes[0]['plugins']}
            for name, digest in expected.items():
                if name.endswith('.so') and '/quantizers/' not in name and not name.endswith('/libavx.so'):
                    assert mapped.get(str(BUILD / name)) == digest, name
            # Upstream stderr is buffered by the router, not forwarded to journald.
            request = urllib.request.Request('http://127.0.0.1:8000/logs/stream/radiance-swift',
                                             headers={'Authorization':'Bearer local'})
            lines = []
            try:
                with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=2) as response:
                    for _ in range(4000):
                        line = response.readline().decode()
                        if not line: break
                        if 'DFlash2 coupled' in line: lines.append(line)
            except TimeoutError:
                pass  # Bounded read of the history; this endpoint otherwise streams forever.
            evidence = ''.join(lines)
            (args.out / 'coupling-evidence.txt').write_text(evidence)
            assert 'DFlash2 coupled LIVE:' in evidence
            assert 'DFlash2 coupled verify completed:' in evidence and 'domain device' in evidence
            receipt['checks_passed'] = True
        except BaseException as exc:
            receipt['error'] = repr(exc)
            raise
        finally:
            receipt['elapsed_s'] = time.time() - started
            write_json(args.out / 'receipt.json', receipt)
        print(json.dumps(receipt))


if __name__ == '__main__':
    main()
