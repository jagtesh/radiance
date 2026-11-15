"""Real MCP protocol/auth against fake inference: no GPU or live service mutations."""
import asyncio
import base64
import json
from pathlib import Path
import tempfile
import unittest

import bcrypt
import httpx
import yaml

from mcp_adapter.config import Registry
from mcp_adapter.http import create_app
from mcp_adapter.runner import Runner

ROOT = Path(__file__).resolve().parents[2]
PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=')
MP4 = b'\0\0\0\x18ftypisom\0\0\0\0isom'
AUTH = 'Basic ' + base64.b64encode(b'legacy-user:legacy-secret').decode()


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.settings = json.loads((ROOT / 'deploy/mcp/config.json').read_text())
        self.settings.update(artifacts_dir=str(self.folder / 'artifacts'), wait_seconds=.03,
                             request_timeout=5, image_directories={k: str(self.folder / k) for k in ('input', 'output', 'temp')})
        for p in self.settings['image_directories'].values(): Path(p).mkdir()
        router = yaml.safe_load((ROOT / 'deploy/llama-swap/config.yaml').read_text())
        self.registry = Registry(self.settings, router)
        self.requests = []
        self.release = asyncio.Event()
        self.hold = False
        self.status = 200
        self.failure = False
        async def backend(request):
            content = await request.aread()
            self.requests.append((request, content))
            if self.failure: raise httpx.ReadTimeout('ambiguous failure')
            if self.hold: await self.release.wait()
            media = MP4 if request.url.path.endswith('/v1/videos') else PNG
            return httpx.Response(self.status, json={'data': [{'b64_json': base64.b64encode(media).decode()}]})
        self.backend = httpx.AsyncClient(transport=httpx.MockTransport(backend), base_url='http://router',
            headers={'Authorization': 'Bearer backend-only-key'})
        self.runner = Runner(self.settings, self.registry, 'unused', client=self.backend)
        account = {'username': 'legacy-user', 'password': bcrypt.hashpw(b'legacy-secret', bcrypt.gensalt(rounds=4)).decode()}
        self.proxy = {'apps': {'http': {'servers': {'comfy': {'routes': [
            {'terminal': True, 'match': [{'not': [{'remote_ip': {'ranges': ['127.0.0.0/8']}}]}],
             'handle': [{'handler': 'static_response', 'status_code': 403}]},
            {'handle': [{'handler': 'authentication', 'providers': {'http_basic': {
                'hash': {'algorithm': 'bcrypt'}, 'accounts': [account]}}}]},
        ]}}}}}
        self.listener = {**self.settings['listeners'][0], 'public_url': 'http://127.0.0.1:4206'}
        self.app = create_app(self.settings, self.listener, self.registry, self.runner, self.proxy)
        self.started, self.stopped = asyncio.Event(), asyncio.Event()
        async def lifecycle():
            async with self.app.app.router.lifespan_context(self.app.app):
                self.started.set()
                await self.stopped.wait()
        self.lifespan_task = asyncio.create_task(lifecycle())
        await self.started.wait()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url='http://127.0.0.1:4206',
            headers={'Authorization': AUTH, 'Accept': 'application/json, text/event-stream'})
        initialized = await self.rpc('initialize', {'protocolVersion': '2025-03-26', 'capabilities': {},
            'clientInfo': {'name': 'existing-client', 'version': '1'}})
        self.assertEqual(initialized['serverInfo']['name'], 'comfyui-simplegen')
        self.assertEqual(initialized['serverInfo']['version'], '1.1.1')

    async def asyncTearDown(self):
        self.release.set()
        await self.client.aclose()
        self.stopped.set()
        await self.lifespan_task
        self.temp.cleanup()

    async def rpc(self, method, params):
        response = await self.client.post('/mcp', json={'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertNotIn('error', data)
        return data['result']

    async def tool(self, name, args):
        return await self.rpc('tools/call', {'name': name, 'arguments': args})

    def state(self, result):
        self.assertFalse(result.get('isError'), result)
        return json.loads(result['content'][0]['text'])

    async def test_existing_tool_names_schemas_and_complete_catalog(self):
        tools = (await self.rpc('tools/list', {}))['tools']
        self.assertEqual({t['name'] for t in tools}, {'generate_image', 'get_generation', 'list_capabilities',
            'upload_image', 'edit_image', 'run_workflow'})
        schema = next(t['inputSchema'] for t in tools if t['name'] == 'generate_image')
        self.assertEqual(schema['required'], ['prompt'])
        self.assertEqual(schema['properties']['model']['enum'], ['krea2', 'krea2-skye', 'qwen-image', 'kroma-031', 'kroma'])
        self.assertEqual(sorted(self.registry.blueprints), ['krea2', 'krea2-edit', 'krea2-skye', 'kroma', 'kroma-031',
                                                            'kroma-enhance', 'qwen-edit', 'qwen-image'])
        self.assertEqual(self.registry.aliases, {})
        # qwen-edit and krea2-skye are router IDs of the qwen-image and krea2 processes; each stays
        # its own workflow here and reaches the router under its own name.
        self.assertEqual(self.registry.resolve('qwen-edit'), 'qwen-edit')
        self.assertEqual(self.registry.blueprints['qwen-edit'].capability, 'image-to-image')
        self.assertEqual(self.registry.resolve('krea2-skye'), 'krea2-skye')
        with self.assertRaisesRegex(ValueError, 'router catalog: krea2-skye'):
            Registry(self.settings, {}, catalog={'krea2', 'krea2-edit', 'kroma', 'kroma-031', 'kroma-enhance',
                                                 'qwen-edit', 'qwen-image'})
        result = await self.tool('list_capabilities', {})
        data = json.loads(result['content'][0]['text'])
        self.assertEqual(len(data['capabilities']), 8)
        self.assertEqual(len(self.requests), 0)

    async def test_legacy_basic_auth_lan_and_private_records(self):
        r = await self.client.post('/mcp', headers={'Authorization': 'Basic invalid'}, json={})
        self.assertEqual(r.status_code, 401)
        r = await self.client.get('/artifacts/not-a-job/result.json', headers={'Authorization': ''})
        self.assertEqual(r.status_code, 401)
        outside = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app, client=('203.0.113.10', 42)),
                                    base_url='http://127.0.0.1:4206')
        async with outside:
            r = await outside.get('/health', headers={'Authorization': AUTH})
            self.assertEqual(r.status_code, 403)
        self.assertEqual((await self.client.get('/health', headers={'Authorization': ''})).status_code, 200)

    async def test_generation_mapping_idempotency_and_public_inline_artifact(self):
        args = {'prompt': 'cup', 'model': 'qwen-image', 'seed': 42, 'request_id': 'retry-1',
                'steps': 3, 'resolution': '512x512'}
        result = await self.tool('generate_image', args)
        state = self.state(result)
        self.assertEqual(state['status'], 'completed')
        self.assertTrue(any(c['type'] == 'image' for c in result['content']))
        request, content = self.requests[0]
        self.assertEqual(request.url.path, '/v1/images/generations')
        self.assertEqual(request.headers['authorization'], 'Bearer backend-only-key')
        self.assertEqual(json.loads(content), {'model': 'qwen-image', 'prompt': 'cup', 'seed': 42, 'steps': 3, 'size': '512x512'})
        again = self.state(await self.tool('generate_image', args))
        self.assertEqual(again['generation_id'], state['generation_id'])
        self.assertEqual(len(self.requests), 1)
        error = await self.tool('generate_image', {**args, 'prompt': 'different'})
        self.assertTrue(error['isError'])
        url = state['artifacts'][0]['url']
        self.assertEqual((await self.client.get(url, headers={'Authorization': ''})).content, PNG)
        self.assertEqual((await self.client.get(state['metadata_url'], headers={'Authorization': ''})).status_code, 401)
        self.assertEqual((await self.client.get(state['metadata_url'])).status_code, 200)
        self.assertIn('![Generated image', state['display_markdown'])

    async def test_named_lora_profile_catalog_generation_edit_and_retry_identity(self):
        tools = (await self.rpc('tools/list', {}))['tools']
        for name in ('generate_image', 'edit_image', 'run_workflow'):
            schema = next(t['inputSchema'] for t in tools if t['name'] == name)
            self.assertIn('lora_profile', schema['properties'])
            self.assertNotIn('lora_profile', schema.get('required', []))
        catalog = self.state(await self.tool('list_capabilities', {}))
        for workflow in ('krea2', 'krea2-edit'):
            entry = next(c for c in catalog['capabilities'] if c['blueprint'] == workflow)
            self.assertIn('skye', entry['lora_profiles'])
        args = {'prompt': 'portrait', 'model': 'krea2', 'lora_profile': 'skye', 'request_id': 'character'}
        state = self.state(await self.tool('generate_image', args))
        self.assertEqual(state['lora_profile'], 'skye')
        self.assertEqual(json.loads(self.requests[-1][1])['lora_profile'], 'skye')
        recipe = json.loads((self.runner.runs_dir / state['recipe']).read_text())
        self.assertEqual(recipe['lora_profile'], 'skye')
        repeated = self.state(await self.tool('generate_image', args))
        self.assertEqual(repeated['generation_id'], state['generation_id'])
        self.assertEqual(len(self.requests), 1)
        error = await self.tool('generate_image', {**args, 'lora_profile': 'base'})
        self.assertTrue(error['isError'])
        self.assertEqual(len(self.requests), 1)
        image = await self.runner.upload_bytes(PNG)
        state = self.state(await self.tool('edit_image', {'prompt': 'blue', 'model': 'krea2-edit',
                          'image': image, 'lora_profile': 'skye'}))
        self.assertEqual(state['lora_profile'], 'skye')
        self.assertEqual(self.requests[-1][0].url.path, '/v1/images/edits')
        self.assertIn(b'name="lora_profile"', self.requests[-1][1])
        self.assertIn(b'skye', self.requests[-1][1])
        state = self.state(await self.tool('run_workflow', {'workflow': 'krea2-skye',
                          'prompt': 'portrait', 'lora_profile': 'base'}))
        self.assertEqual(state['lora_profile'], 'base')
        self.assertEqual(json.loads(self.requests[-1][1])['lora_profile'], 'base')
        for workflow in ('qwen-image', 'qwen-edit', 'kroma', 'kroma-031', 'kroma-enhance'):
            entry = next(c for c in catalog['capabilities'] if c['blueprint'] == workflow)
            self.assertNotIn('lora_profiles', entry)
            self.assertNotIn('default_lora_profile', entry)
        count = len(self.requests)
        for args in ({'prompt': 'portrait', 'model': 'krea2', 'lora_profile': '../missing'},
                     {'prompt': 'portrait', 'model': 'qwen-image', 'lora_profile': 'default'},
                     {'prompt': 'portrait', 'model': 'kroma', 'lora_profile': 'default'}):
            result = await self.tool('generate_image', args)
            self.assertTrue(result['isError'])
        self.assertEqual(len(self.requests), count)

    async def test_default_lora_profile_is_recorded_when_omitted(self):
        state = self.state(await self.tool('generate_image', {'prompt': 'portrait', 'model': 'krea2'}))
        self.assertEqual(state['lora_profile'], 'default')
        self.assertNotIn('lora_profile', json.loads(self.requests[-1][1]))
        image = await self.runner.upload_bytes(PNG)
        state = self.state(await self.tool('edit_image', {'prompt': 'blue', 'model': 'krea2-edit', 'image': image}))
        self.assertEqual(state['lora_profile'], 'default')

    async def test_qwen_and_kroma_do_not_inherit_krea_defaults(self):
        for model in ('qwen-image', 'kroma'):
            state = self.state(await self.tool('generate_image', {'prompt': 'portrait', 'model': model}))
            self.assertNotIn('lora_profile', state)
            self.assertNotIn('lora_profile', json.loads(self.requests[-1][1]))
        for bp in self.registry.blueprints.values():
            if bp.lora_profiles:
                # krea2-skye is the one worker whose default stack is not the shared one.
                self.assertEqual(bp.default_lora_profile, 'skye' if bp.name == 'krea2-skye' else 'default')

    async def test_ticket_upload_retry_edit_and_existing_input(self):
        ticket = self.state(await self.tool('upload_image', {}))
        response = await self.client.put(ticket['upload_url'], content=PNG, headers={'Authorization': ''})
        self.assertEqual(response.status_code, 200)
        image = response.json()['image']
        self.assertEqual((await self.client.put(ticket['upload_url'], content=PNG, headers={'Authorization': ''})).json()['image'], image)
        self.assertEqual((await self.client.put(ticket['upload_url'], content=PNG + b'different', headers={'Authorization': ''})).status_code, 409)
        state = self.state(await self.tool('edit_image', {'prompt': 'blue', 'image': image, 'seed': 42}))
        self.assertEqual(state['status'], 'completed')
        request, body = self.requests[-1]
        self.assertEqual(request.url.path, '/v1/images/edits')
        self.assertIn(b'qwen-edit', body)
        self.assertIn(PNG, body)
        (Path(self.settings['image_directories']['output']) / 'old.png').write_bytes(PNG)
        state = self.state(await self.tool('edit_image', {'prompt': 'red', 'image': 'old.png [output]'}))
        self.assertEqual(state['status'], 'completed')
        for value in ('/etc/passwd', '../../outside.png', 'http://example.test/a.png'):
            result = await self.tool('edit_image', {'prompt': 'x', 'image': value})
            self.assertTrue(result['isError'])

    async def test_pending_disconnect_recovery_and_restart_does_not_replay(self):
        self.hold = True
        state = self.state(await self.tool('generate_image', {'prompt': 'cup', 'request_id': 'pending'}))
        self.assertEqual(state['status'], 'pending')
        self.assertEqual(len(self.requests), 1)
        self.release.set()
        state = self.state(await self.tool('get_generation', {'generation_id': state['generation_id']}))
        self.assertEqual(state['status'], 'completed')
        # New runner over the same durable request/artifact directory recovers without replay.
        replacement = Runner(self.settings, self.registry, 'unused', client=self.backend)
        state = await replacement.generate('cup', request_id='pending', wait_seconds=.1)
        self.assertEqual(state['status'], 'completed')
        self.assertEqual(len(self.requests), 1)
        self.release.clear()
        task = asyncio.create_task(self.runner.generate('second', request_id='disconnect', wait_seconds=10))
        await asyncio.sleep(.03)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError): await task
        self.release.set()
        await asyncio.gather(*self.runner.tasks.values())
        state = await self.runner.generate('second', request_id='disconnect', wait_seconds=.1)
        self.assertEqual(state['status'], 'completed')
        self.assertEqual(len(self.requests), 2)

    async def test_uncertain_backend_failure_is_not_resubmitted(self):
        self.failure = True
        state = await self.runner.generate('cup', request_id='network-failure', wait_seconds=1)
        self.assertEqual(state['status'], 'submission_unknown')
        state = await self.runner.generate('cup', request_id='network-failure', wait_seconds=1)
        self.assertEqual(state['status'], 'submission_unknown')
        self.assertEqual(len(self.requests), 1)
        self.failure = False
        self.status = 429
        state = await self.runner.generate('cup', request_id='full-queue', wait_seconds=1)
        self.assertEqual(state['status'], 'failed')
        self.assertIn('429', state['error'])

    async def test_interrupted_durable_record_is_not_resubmitted(self):
        self.hold = True
        state = await self.runner.generate('cup', request_id='interrupted', wait_seconds=.01)
        job = state['generation_id']
        await self.runner.close()
        replacement = Runner(self.settings, self.registry, 'unused', client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))))
        try:
            state = await replacement.generate('cup', request_id='interrupted', wait_seconds=.01)
            self.assertEqual(state['generation_id'], job)
            self.assertEqual(state['status'], 'submission_unknown')
            self.assertEqual(len(self.requests), 1)
        finally: await replacement.close()
