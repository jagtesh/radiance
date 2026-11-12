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
    def test_llm_plus_one_or_images_without_llm_and_manual_unload(self):
        policy = {
            'evict_costs': {'radiance-swift': 100, 'radiance-qwen-amd': 100},
            'sets': {
                'llm-and-one-image': '(radiance-swift | radiance-qwen-amd) & (kreation | krea2-edit | moss | qwen-image | qwen-edit | z-image)',
                'images-without-llm': '(qwen-image | qwen-edit) & (kreation | krea2-edit) & moss & z-image',
                'exclusive-workflows': '+auto:orphans',
            },
        }
        deployed = ' '.join((ROOT / 'deploy/llama-swap/config.yaml').read_text().split())
        for expression in policy['sets'].values():
            self.assertTrue(expression in deployed, "deployed matrix rule differs: " + expression)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            models = {}
            names = ('radiance-swift', 'radiance-qwen-amd', 'qwen-image', 'qwen-edit', 'kreation', 'krea2-edit', 'moss', 'z-image', 'heavy')
            for name in names:
                profile = {'id': name, 'kind': 'radiance-image', 'peak_vram_mib': 1024,
                           'command': [sys.executable, str(ROOT / 'tests/inference/fake_native_image.py'),
                                       '--port', '{port}', '--expect-env', 'FAKE_HOME={root}/a b'],
                           'environment': {'FAKE_HOME': '{root}/a b'}}
                models[name] = radiance_profiles.apply(
                    {'useModelName': name, 'checkEndpoint': '/health', 'ttl': 0}, profile)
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
                    request('radiance-swift')
                    request('qwen-image')
                    self.assertEqual(running(), {'radiance-swift', 'qwen-image'})
                    request('krea2-edit')
                    self.assertEqual(running(), {'radiance-swift', 'krea2-edit'})
                    request('kreation')
                    self.assertEqual(running(), {'radiance-swift', 'kreation'})
                    self.assertEqual(call('/api/models/unload/radiance-swift', method='POST')[0], 200)
                    for name in ('qwen-image', 'moss', 'z-image'):
                        request(name)
                    self.assertEqual(running(), {'kreation', 'qwen-image', 'moss', 'z-image'})
                    request('krea2-edit')
                    self.assertEqual(running(), {'krea2-edit', 'qwen-image', 'moss', 'z-image'})
                    request('qwen-edit')
                    self.assertEqual(running(), {'krea2-edit', 'qwen-edit', 'moss', 'z-image'})
                    request('radiance-swift')
                    resident = running()
                    self.assertIn('radiance-swift', resident)
                    self.assertEqual(len(resident), 2)
                    request('heavy')
                    self.assertEqual(running(), {'heavy'})
                finally:
                    router.terminate()
                    router.wait(timeout=15)


if __name__ == '__main__':
    unittest.main()
