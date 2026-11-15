"""Exercise coexistence and eviction using the pinned router and CPU fake workers.

Each model is started by the generated direct command, so this also covers the
${PORT} macro and per-model env reaching the launched process.
"""
import json
import os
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

# The router under test: the installed one, or LLAMA_SWAP_BIN (a candidate before a switch).
ROUTER = os.environ.get('LLAMA_SWAP_BIN', str(ROOT / 'runtime/llama-swap/llama-swap'))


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
                router = subprocess.Popen([ROUTER, '-config', str(path),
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


class CoresidentRouterTests(unittest.TestCase):
    """The deployed shape (one co-resident set, engine-sized concurrencyLimit, per-ID parameter sets
    and aliases on a shared process) against the installed router binary and CPU fake workers."""

    def test_router_never_evicts_routes_ids_and_bounds_admission(self):
        import concurrent.futures
        fake = [sys.executable, str(ROOT / 'tests/inference/fake_native_image.py'), '--port', '{port}']

        def model(name, **extra):
            profile = {'id': name, 'kind': 'radiance-image', 'peak_vram_mib': 1024, 'command': fake}
            return radiance_profiles.apply({'useModelName': name, 'checkEndpoint': '/health', 'ttl': 0, **extra},
                                           profile, manager='off')
        models = {
            'radiance-swift': model('radiance-swift', concurrencyLimit=3),
            'krea2': model('krea2', filters={'setParamsByID': {'krea2-skye': {'lora_profile?': 'skye'}}}),
            'qwen-image': model('qwen-image', aliases=['qwen-edit']),
        }
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            port = free_port()
            config = {'startPort': free_port(), 'healthCheckTimeout': 15, 'models': models,
                      'includeAliasesInList': True,
                      'routing': {'router': {'use': 'matrix', 'settings': {'matrix': {
                          'sets': radiance_profiles.coresident(list(models))}}}}}
            path = folder / 'router.json'
            path.write_text(json.dumps(config))
            base = f'http://127.0.0.1:{port}'

            def call(route, body=None):
                request = urllib.request.Request(base + route, data=None if body is None else json.dumps(body).encode(),
                                                 headers={'Content-Type': 'application/json'})
                try:
                    with urllib.request.urlopen(request, timeout=25) as response:
                        data = response.read()
                        try:
                            data = json.loads(data)
                        except ValueError:
                            pass
                        return response.status, data, response.headers
                except urllib.error.HTTPError as error:
                    return error.code, error.read(), error.headers

            def running():
                return {m['model'] for m in call('/running')[1]['running']}

            with (folder / 'router.log').open('wb') as log:
                router = subprocess.Popen([ROUTER, '-config', str(path),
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
                    ids = {m['id'] for m in call('/v1/models')[1]['data']}
                    self.assertLessEqual({'krea2', 'krea2-skye', 'qwen-image', 'qwen-edit', 'radiance-swift'}, ids)
                    # Requesting image models never stops the text model: only the engines' memory
                    # manager may stop an engine.
                    self.assertEqual(call('/v1/images/generations', {'model': 'radiance-swift', 'prompt': 'x'})[0], 200)
                    status, body, _ = call('/v1/images/generations', {'model': 'krea2-skye', 'prompt': 'x'})
                    self.assertEqual((status, body['received']), (200, {'model': 'krea2', 'prompt': 'x',
                                                                        'lora_profile': 'skye'}))
                    # Set-if-undefined: the client's own choice stands.
                    body = call('/v1/images/generations', {'model': 'krea2-skye', 'prompt': 'x',
                                                           'lora_profile': 'base'})[1]
                    self.assertEqual(body['received']['lora_profile'], 'base')
                    self.assertNotIn('lora_profile', call('/v1/images/generations',
                                                          {'model': 'krea2', 'prompt': 'x'})[1]['received'])
                    edit = call('/v1/images/generations', {'model': 'qwen-edit', 'prompt': 'x'})[1]
                    image = call('/v1/images/generations', {'model': 'qwen-image', 'prompt': 'x'})[1]
                    self.assertEqual(edit['port'], image['port'])
                    self.assertEqual(running(), {'radiance-swift', 'krea2', 'qwen-image'})
                    # concurrencyLimit admits that many at once (no router-side serialising) and
                    # answers 429 with Retry-After past it, as the engine itself would.
                    with concurrent.futures.ThreadPoolExecutor(6) as pool:
                        results = list(pool.map(lambda _: call('/v1/images/generations', {
                            'model': 'radiance-swift', 'prompt': 'x', 'hold_seconds': 1.5}), range(6)))
                    statuses = sorted(r[0] for r in results)
                    self.assertEqual(statuses, [200, 200, 200, 429, 429, 429])
                    self.assertTrue(all(r[2].get('Retry-After') for r in results if r[0] == 429))
                    self.assertEqual(running(), {'radiance-swift', 'krea2', 'qwen-image'})
                finally:
                    router.terminate()
                    router.wait(timeout=15)


if __name__ == '__main__':
    unittest.main()
