"""Native HTTP contracts through radiance manager using in-memory responses, without inference."""
import base64
from email.parser import BytesParser
import json
from pathlib import Path
import tempfile
import unittest

import httpx

from mcp_adapter.config import load
from mcp_adapter.runner import Runner
from mcp_adapter.server import create_server

ROOT = Path(__file__).resolve().parents[2]
PNG = b'\x89PNG\r\n\x1a\nmock-output'

class NativeContractTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.settings, _, self.registry = load(ROOT / 'deploy/mcp/config.json')
        self.settings.update(artifacts_dir=str(self.root / 'artifacts'), request_timeout=5,
            image_directories={kind: str(self.root / kind) for kind in ('input', 'output', 'temp')})
        for folder in self.settings['image_directories'].values(): Path(folder).mkdir()
        (self.root / 'input/a.png').write_bytes(b'\x89PNG\r\n\x1a\nfirst-reference')
        (self.root / 'input/b.png').write_bytes(b'\x89PNG\r\n\x1a\nsecond-reference')
        self.requests = []
        self.status = 200
        async def respond(request):
            content = await request.aread()
            self.requests.append((request, content))
            if self.status == 429:
                return httpx.Response(429, headers={'Retry-After': '3'}, json={'error': {'message': 'capacity busy'}})
            return httpx.Response(200, json={'data': [{'b64_json': base64.b64encode(PNG).decode()}]})
        self.client = httpx.AsyncClient(base_url='http://router', headers={'Authorization': 'Bearer fixture-key'},
            transport=httpx.MockTransport(respond))
        self.runner = Runner(self.settings, self.registry, 'unused', client=self.client)

    async def asyncTearDown(self):
        await self.runner.close()
        self.temp.cleanup()

    async def test_generation_preserves_native_fields_and_idempotency(self):
        result = await self.runner.generate('cup', 'krea2', 42, 'request-1', size=(1024,1024), steps=8,
            parameters={'lora_profile': 'skye'})
        self.assertEqual(result['status'], 'completed')
        request, content = self.requests[0]
        self.assertEqual(request.url.path, '/v1/images/generations')
        self.assertEqual(request.headers['Authorization'], 'Bearer fixture-key')
        self.assertEqual(json.loads(content), {'model':'krea2','prompt':'cup','seed':42,
            'size':'1024x1024','steps':8,'lora_profile':'skye'})
        again = await self.runner.generate('cup', 'krea2', 42, 'request-1', size=(1024,1024), steps=8,
            parameters={'lora_profile':'skye'})
        self.assertEqual(again['generation_id'], result['generation_id'])
        self.assertEqual(len(self.requests),1)
        self.assertEqual((self.runner.runs_dir / result['artifacts'][0]['path']).read_bytes(),PNG)

    async def test_ordered_two_reference_edits_and_resolution(self):
        result = await self.runner.generate('combine','qwen-edit',42,'ordered',image=['a.png','b.png'],size=(1024,1024))
        self.assertEqual(result['status'],'completed')
        request,content=self.requests[0]
        self.assertEqual(request.url.path,'/v1/images/edits')
        message=BytesParser().parsebytes(('Content-Type: '+request.headers['Content-Type']+'\r\nMIME-Version: 1.0\r\n\r\n').encode()+content)
        parts=message.get_payload()
        images=[part.get_payload(decode=True) for part in parts if part.get_param('name',header='content-disposition')=='image[]']
        self.assertEqual(images,[(self.root/'input/a.png').read_bytes(),(self.root/'input/b.png').read_bytes()])
        self.assertIn(b'1024x1024',content)
        with self.assertRaisesRegex(ValueError,'request_id already used'):
            await self.runner.generate('combine','qwen-edit',42,'ordered',image=['b.png','a.png'],size=(1024,1024))

    async def test_single_reference_is_backward_compatible_and_bounds_are_per_model(self):
        result=await self.runner.generate('edit','krea2-edit',42,image='a.png',parameters={'lora_profile':'default'})
        self.assertEqual(result['status'],'completed')
        self.assertIn(b'name="image";',self.requests[0][1])
        for model,images in [('krea2-edit',['a.png']*3),('kroma-enhance',['a.png','b.png']),('qwen-edit',['a.png']*3)]:
            with self.assertRaisesRegex(ValueError,'reference images'):
                await self.runner.generate('edit',model,image=images)
        self.assertEqual(len(self.requests),1)

    async def test_capacity_failure_retains_retry_after_without_replay(self):
        self.status=429
        result=await self.runner.generate('cup','qwen-image',42)
        self.assertEqual(result['status'],'failed')
        self.assertEqual(result['retry_after'],'3')
        self.assertIn('capacity busy',result['error'])
        self.assertEqual(len(self.requests),1)

    async def test_tool_schema_accepts_multiple_images_and_edit_resolution(self):
        server=create_server(self.registry,self.runner,'http://fixture:4209')
        tools={tool.name:tool for tool in await server.list_tools()}
        edit=tools['edit_image'].input_schema
        self.assertIn('resolution',edit['properties'])
        self.assertIn('array',json.dumps(edit['properties']['image']))
        self.assertIn('string',json.dumps(edit['properties']['image']))
        from mcp_adapter.config import parse_ini
        engine=parse_ini((ROOT/'radiance.conf').read_text())['model:qwen-image']
        self.assertEqual(self.registry.blueprints['qwen-edit'].max_reference_images,
                         int([v for k,v in engine if k=='image-gen-max-refs'][-1]))

    def test_reference_bounds_reject_invalid_configuration(self):
        from mcp_adapter.config import Blueprint
        for value in (0, -1, True, "2"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'positive integer'):
                Blueprint('edit', 'image-to-image', 'test', max_reference_images=value)
        with self.assertRaisesRegex(ValueError, 'image-input'):
            Blueprint('text', 'text-to-image', 'test', max_reference_images=2)
