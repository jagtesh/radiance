"""Exercise coexistence and eviction using the pinned router and CPU fake workers."""
import asyncio
import json
from pathlib import Path
import shlex
import sys
import tempfile
import unittest

from aiohttp import ClientSession, ClientTimeout
from inference_service.config import ROOT, load
from test_services import free_port


class MatrixTests(unittest.IsolatedAsyncioTestCase):
    async def test_llm_plus_one_or_images_without_llm_and_manual_unload(self):
        policy = {
            'evict_costs': {'radiance-swift': 100, 'radiance-qwen-amd': 100},
            'sets': {
                'llm-and-one-image': '(radiance-swift | radiance-qwen-amd) & (qwen-image | qwen-edit | kreation | krea2-edit | moss | z-image)',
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
                profile = load(ROOT / 'deploy/llama-swap/profiles/pytorch-krea2.json')
                profile['id'] = name
                profile['worker']['command'] = [sys.executable, str(ROOT / 'tests/inference/fake_torch_worker.py')]
                path = folder / (name + '.json')
                path.write_text(json.dumps(profile))
                models[name] = {'cmd': shlex.join([sys.executable, '-m', 'inference_service', '--config', str(path)]) + ' --port ${PORT}',
                                'useModelName': name, 'checkEndpoint': '/health', 'ttl': 0}
            port = free_port()
            config = {'startPort': free_port(), 'healthCheckTimeout': 15, 'models': models,
                      'routing': {'router': {'use': 'matrix', 'settings': {'matrix': policy}}}}
            path = folder / 'router.json'
            path.write_text(json.dumps(config))
            with (folder / 'router.log').open('wb') as log:
                router = await asyncio.create_subprocess_exec(str(ROOT / 'build/llama-swap/llama-swap'),
                    '-config', str(path), '-listen', f'127.0.0.1:{port}', stdout=log, stderr=log, cwd=ROOT)
                try:
                    async with ClientSession(timeout=ClientTimeout(total=25)) as session:
                        base = f'http://127.0.0.1:{port}'
                        async with asyncio.timeout(10):
                            while True:
                                try:
                                    async with session.get(base + '/health') as r:
                                        if r.status == 200: break
                                except OSError: pass
                                await asyncio.sleep(.03)
                        async def request(name):
                            async with session.post(base + '/v1/images/generations', json={'model': name, 'prompt': 'cup'}) as r:
                                self.assertEqual(r.status, 200, await r.text())
                        async def running():
                            async with session.get(base + '/running') as r:
                                return {m['model'] for m in (await r.json())['running']}
                        await request('radiance-swift')
                        await request('qwen-image')
                        self.assertEqual(await running(), {'radiance-swift', 'qwen-image'})
                        await request('krea2-edit')
                        self.assertEqual(await running(), {'radiance-swift', 'krea2-edit'})
                        await request('kreation')
                        self.assertEqual(await running(), {'radiance-swift', 'kreation'})
                        async with session.post(base + '/api/models/unload/radiance-swift') as r:
                            self.assertEqual(r.status, 200)
                        for name in ('qwen-image', 'moss', 'z-image'): await request(name)
                        self.assertEqual(await running(), {'kreation', 'qwen-image', 'moss', 'z-image'})
                        await request('krea2-edit')
                        self.assertEqual(await running(), {'krea2-edit', 'qwen-image', 'moss', 'z-image'})
                        await request('qwen-edit')
                        self.assertEqual(await running(), {'krea2-edit', 'qwen-edit', 'moss', 'z-image'})
                        await request('radiance-swift')
                        resident = await running()
                        self.assertIn('radiance-swift', resident)
                        self.assertEqual(len(resident), 2)
                        await request('heavy')
                        self.assertEqual(await running(), {'heavy'})
                finally:
                    router.terminate()
                    await asyncio.wait_for(router.wait(), 15)
