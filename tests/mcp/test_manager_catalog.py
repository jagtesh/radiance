"""The adapter's catalog and key come from radiance manager's radiance.conf (llama-swap's config.yaml
is gone), and it names its backend as the manager. No inference, no live service."""
import io
import json
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import httpx

from mcp_adapter import config as adapter_config
from mcp_adapter.config import Registry, load

ROOT = Path(__file__).resolve().parents[2]
SECRET = 'adapter-test-key-7f3a'


def write_tree(folder):
    (folder / 'keys').write_text(f'# the manager\'s keys\n{SECRET}\n')
    (folder / 'presets.json').write_text(json.dumps({
        '_comment': 'x', 'krea2-skye': {'model': 'krea2', 'params': {'lora_profile?': 'skye'}}}))
    (folder / 'radiance.conf').write_text(
        '[global]\nmem-calib = x.json  # an engine option, ignored\n'
        '[model:krea2]\nuse = image\nmodel-meta = name=krea2\nmodel-meta = checkpoint.route=krea2\n'
        '[model:qwen-image]\nuse = image\n'
        '[manager:qwen-image]\naliases = qwen-edit, qwen-other   ; two\n'
        '[model:old]\n[manager:old]\nenabled = off\n'
        '[manager]\napi-keys-file = keys\npresets = presets.json\n')
    return folder / 'radiance.conf'


class ManagerCatalogTests(unittest.TestCase):
    def test_ids_are_the_managers_models_aliases_and_presets(self):
        with tempfile.TemporaryDirectory() as temp:
            conf = write_tree(Path(temp))
            ids, key = adapter_config.manager_catalog(conf)
            self.assertEqual(ids, {'krea2', 'qwen-image', 'qwen-edit', 'qwen-other', 'krea2-skye'})
            self.assertEqual(key, SECRET)

    def test_load_reads_radiance_conf_and_asks_the_manager_with_its_key(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            conf = write_tree(folder)
            settings = json.loads((ROOT / 'deploy/mcp/config.json').read_text())
            settings.pop('router_config', None)
            settings['radiance_config'] = str(conf)
            settings['default_workflow'] = 'qwen-image'
            settings['workflows'] = {'qwen-image': {'capability': 'text-to-image', 'description': 'q'},
                                     'qwen-edit': {'capability': 'image-to-image', 'description': 'e'},
                                     'krea2-skye': {'capability': 'text-to-image', 'description': 'k'}}
            path = folder / 'mcp.json'
            path.write_text(json.dumps(settings))
            seen = {}

            def listed(url, key, timeout=5):
                seen['key'] = key
                return None   # the manager is down: the config's own IDs decide
            out = io.StringIO()
            with mock.patch.object(adapter_config, 'listed_ids', listed), redirect_stdout(out), redirect_stderr(out):
                loaded, key, registry = load(path)
            self.assertEqual(seen['key'], SECRET)
            self.assertEqual(key, SECRET)
            self.assertEqual(set(registry.blueprints), {'qwen-image', 'qwen-edit', 'krea2-skye'})
            self.assertNotIn(SECRET, out.getvalue())
            self.assertNotIn(SECRET, repr(registry.__dict__))
            # A workflow the manager does not route is refused.
            settings['workflows']['kroma'] = {'capability': 'text-to-image', 'description': 'n'}
            path.write_text(json.dumps(settings))
            with mock.patch.object(adapter_config, 'listed_ids', listed), \
                    self.assertRaisesRegex(ValueError, 'router catalog: kroma'):
                load(path)

    def test_the_deployed_workflows_are_all_served_by_the_checked_in_radiance_conf(self):
        settings = json.loads((ROOT / 'deploy/mcp/config.json').read_text())
        self.assertNotIn('router_config', settings)
        self.assertEqual(Path(settings['radiance_config']), ROOT / 'radiance.conf')
        ids, _ = adapter_config.manager_catalog(ROOT / 'radiance.conf', keys=False)
        missing = set(settings['workflows']) - ids
        self.assertFalse(missing, f'MCP workflows the manager does not route: {missing}')
        Registry(settings, ids)
        for name, spec in settings['workflows'].items():
            if 'lora_profiles_file' in spec:
                self.assertTrue(Path(spec['lora_profiles_file']).is_file(), name)

    def test_qwen_edit_reference_limit_matches_the_engine_option(self):
        settings = json.loads((ROOT / 'deploy/mcp/config.json').read_text())
        sections = adapter_config.parse_ini((ROOT / 'radiance.conf').read_text())
        refs = [v for k, v in sections['model:qwen-image'] if k == 'image-gen-max-refs']
        self.assertEqual(settings['workflows']['qwen-edit']['max_reference_images'], int(refs[-1]))


class BackendLabelTests(unittest.IsolatedAsyncioTestCase):
    async def test_health_and_records_name_the_manager(self):
        from mcp_adapter.http import create_app
        from mcp_adapter.runner import Runner
        settings = json.loads((ROOT / 'deploy/mcp/config.json').read_text())
        ids, _ = adapter_config.manager_catalog(ROOT / 'radiance.conf', keys=False)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            settings.update(artifacts_dir=str(folder / 'artifacts'), wait_seconds=.03, request_timeout=5,
                            image_directories={k: str(folder / k) for k in ('input', 'output', 'temp')})
            for p in settings['image_directories'].values():
                Path(p).mkdir()
            registry = Registry(settings, ids)
            png = b'\x89PNG\r\n\x1a\nx'

            async def backend(request):
                import base64
                return httpx.Response(200, json={'data': [{'b64_json': base64.b64encode(png).decode()}]})
            client = httpx.AsyncClient(transport=httpx.MockTransport(backend), base_url='http://router')
            runner = Runner(settings, registry, 'unused', client=client)
            listener = {**settings['listeners'][0], 'public_url': 'http://127.0.0.1:4206'}
            import bcrypt
            account = {'username': 'u', 'password': bcrypt.hashpw(b'p', bcrypt.gensalt(rounds=4)).decode()}
            proxy = {'apps': {'http': {'servers': {'comfy': {'routes': [
                {'terminal': True, 'match': [{'not': [{'remote_ip': {'ranges': ['127.0.0.0/8']}}]}],
                 'handle': [{'handler': 'static_response', 'status_code': 403}]},
                {'handle': [{'handler': 'authentication', 'providers': {'http_basic': {
                    'hash': {'algorithm': 'bcrypt'}, 'accounts': [account]}}}]}]}}}}}
            app = create_app(settings, listener, registry, runner, proxy)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url='http://127.0.0.1:4206') as http:
                health = (await http.get('/health')).json()
            self.assertEqual(health['backend'], 'radiance-manager')
            result = await runner.generate('cup', 'qwen-image', 42)
            self.assertNotIn('llama-swap', json.dumps(result))
            records = list((folder / 'artifacts').rglob('*.json'))
            self.assertTrue(records)
            for r in records:
                self.assertNotIn('llama-swap', r.read_text(), r)
            self.assertNotIn('llama-swap', json.dumps(registry.blueprints['qwen-image'].catalog()))
            await client.aclose()


if __name__ == '__main__':
    unittest.main()
