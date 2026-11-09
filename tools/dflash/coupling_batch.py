#!/usr/bin/env python3
"""Run the authorized isolated coupling batch, restoring serving in finally."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/dflash-coupling16'


def get(path):
    with urllib.request.urlopen('http://127.0.0.1:8000'+path, timeout=5) as r:
        return r.read().decode()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', action='store_true', required=True)
    args = ap.parse_args()
    assert subprocess.call(['systemctl', 'is-active', '--quiet', 'llama-swap.service']) == 0
    with urllib.request.urlopen('http://127.0.0.1:18518/stats', timeout=5) as r:
        stats = json.load(r)
    assert stats['in_flight'] == 0, 'Serving request active; defer the batch'
    receipt = {'authorized': 'User: yes you may do anything necessary',
               'before': stats, 'runs': [], 'restored': False}
    assert not (OUT/'batch.json').exists(), 'Use fresh outputs; do not overwrite a prior run'
    try:
        subprocess.run(['systemctl', 'stop', 'llama-swap.service'], check=True)
        for mode in ('off', 'on'):
            for context in (5000, 70000):
                name = f'{mode}-{context}'
                print('Starting '+name, flush=True)
                result = subprocess.run([sys.executable, str(ROOT/'tools/dflash/launch.py'),
                    '--profile', str(OUT/f'profile-{mode}.json'),
                    '--suite', str(OUT/f'suite-{context}.json'),
                    '--runner', str(ROOT/'build/rebased-gpu/bin/rad-dflash-bench'),
                    '--out', str(OUT/name)], cwd=ROOT)
                receipt['runs'].append({'name': name, 'returncode': result.returncode})
                (OUT/'batch.json').write_text(json.dumps(receipt, indent=2)+'\n')
                if result.returncode:
                    raise RuntimeError(name+' failed; router will be restored')
    finally:
        subprocess.run(['systemctl', 'start', 'llama-swap.service'], check=True)
        deadline = time.monotonic()+90
        while time.monotonic() < deadline:
            try:
                if get('/health') == 'OK':
                    break
            except OSError:
                pass
            time.sleep(.5)
        else:
            raise RuntimeError('Router did not restore')
        # Load Swift again through the real serving route, without printing the key.
        import yaml
        key = yaml.safe_load((ROOT/'build/llama-swap/active.yaml').read_text())['apiKeys'][0]
        body = {'model': 'radiance-swift', 'messages': [{'role': 'user', 'content': 'Reply with READY.'}],
                'temperature': 0, 'max_tokens': 32, 'reasoning_effort': 'none'}
        req = urllib.request.Request('http://127.0.0.1:8000/v1/chat/completions',
            data=json.dumps(body).encode(), headers={'Authorization': 'Bearer '+key,
                                                   'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=600) as response:
            receipt['restoration_response'] = json.load(response)
        with urllib.request.urlopen('http://127.0.0.1:18518/server_info', timeout=10) as r:
            receipt['restored_server_info'] = json.load(r)
        receipt['restored'] = True
        (OUT/'batch.json').write_text(json.dumps(receipt, indent=2)+'\n')
        print('Router and Swift restored', flush=True)


if __name__ == '__main__':
    main()
