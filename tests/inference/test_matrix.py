"""Exercise coexistence and eviction using the pinned router and CPU fake workers.

Each model is started by the generated direct command, so this also covers the
${PORT} macro and per-model env reaching the launched process.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

from support import ROOT, free_port
import radiance_profiles


class MatrixTests(unittest.TestCase):
    def test_the_deployed_matrix_is_one_coresident_set(self):
        # docs/MEMORY_PRESSURE.md §5.5: the router never evicts by name; the engines arbitrate.
        import yaml
        config = yaml.safe_load((ROOT / 'deploy/llama-swap/config.yaml').read_text())
        sets = config['routing']['router']['settings']['matrix']['sets']
        self.assertEqual(sets, radiance_profiles.coresident(list(config['models'])))

    def test_one_model_at_a_time(self):
        # The rollback matrix (mem-manager off): each request evicts whatever was resident.
        policy = {
            'evict_costs': {'radiance-swift': 100, 'radiance-qwen-amd': 100},
            'sets': {
                'exclusive-workflows': '+auto:orphans',
            },
        }
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            models = {}
            names = ('radiance-swift', 'radiance-qwen-amd', 'qwen-image', 'qwen-edit', 'krea2', 'krea2-edit', 'moss', 'z-image', 'heavy')
            for name in names:
                profile = {'id': name, 'kind': 'radiance-image', 'peak_vram_mib': 1024,
                           'command': [sys.executable, str(ROOT / 'tests/inference/fake_native_image.py'),
                                       '--port', '{port}', '--expect-env', 'FAKE_HOME={root}/a b'],
                           'environment': {'FAKE_HOME': '{root}/a b'}}
                models[name] = radiance_profiles.apply(
                    {'useModelName': name, 'checkEndpoint': '/health', 'ttl': 0}, profile, manager='off')
                self.assertIn('--port ${PORT}', models[name]['cmd'])
            port = free_port()
            config = {'startPort': free_port(), 'healthCheckTimeout': 15, 'models': models,
                      'routing': {'router': {'use': 'matrix', 'settings': {'matrix': policy}}}}
            path = folder / 'router.json'
            path.write_text(json.dumps(config))
            base = f'http://127.0.0.1:{port}'

            def call(route, body=None, method=None):
                request = urllib.request.Request(base + route, method=method,
                    data=None if body is None else json.dumps(body).encode(),
                    headers={'Content-Type': 'application/json'})
                with urllib.request.urlopen(request, timeout=25) as response:
                    return response.status, response.read()

            def request(name):
                try:
                    status, _ = call('/v1/images/generations', {'model': name, 'prompt': 'cup'})
                except urllib.error.HTTPError as error:
                    self.fail(f'{name}: HTTP {error.code}: {error.read()[:400]}')
                self.assertEqual(status, 200)

            def running():
                return {m['model'] for m in json.loads(call('/running')[1])['running']}

            with (folder / 'router.log').open('wb') as log:
                router = subprocess.Popen([str(ROOT / 'runtime/llama-swap/llama-swap'), '-config', str(path),
                                           '-listen', f'127.0.0.1:{port}'], stdout=log, stderr=log, cwd=ROOT)
                try:
                    deadline = time.monotonic() + 10
                    while True:
                        try:
                            if call('/health')[0] == 200:
                                break
                        except OSError:
                            if time.monotonic() >= deadline:
                                raise
                        time.sleep(.03)
                    # One model at a time: every request evicts whatever was resident.
                    for name in ('radiance-swift', 'qwen-image', 'krea2-edit', 'krea2', 'qwen-edit',
                                 'radiance-swift'):
                        request(name)
                        self.assertEqual(running(), {name})
                    request('heavy')
                    self.assertEqual(running(), {'heavy'})
                finally:
                    router.terminate()
                    router.wait(timeout=15)


if __name__ == '__main__':
    unittest.main()
