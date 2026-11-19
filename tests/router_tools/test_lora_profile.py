"""scripts/lora-profile.py edits lora.conf, the file radiance.conf's lora-conf names: [MODEL] lists
the model's LoRAs, [MODEL:PROFILE] a stack. It edits in place (comments and order kept), adds a
lora-dir file to [MODEL] when a change names one, and renders the changed profile once through the
manager; the model re-reads the file, so nothing is stopped."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fakes import ROOT, SECRET, Server, authorized

CONF = """# krea2's LoRAs
[krea2]
skye = skye-v1-trigger.safetensors   # the character
realism = realism_engine_v3.safetensors

[krea2:default]
realism = 0.8

[krea2:skye]
skye = 0.8
realism = 1.2

[qwen-image]
skye = qwen-skye.safetensors
"""


class LoraProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        d = self.d = Path(self.temp.name)
        (d / 'loras').mkdir()
        for name in ('skye-v1-trigger.safetensors', 'realism_engine_v3.safetensors', 'darkbrush.safetensors'):
            (d / 'loras' / name).write_bytes(b'')
        self.lconf = d / 'lora.conf'
        self.lconf.write_text(CONF)
        (d / 'keys').write_text(SECRET + '\n')
        self.renders = []

        def manager(srv, method, path, headers, body):
            import json
            if not authorized(headers):
                return 401, {'error': {'message': 'a valid API key is required'}}
            if path == '/v1/images/generations':
                self.renders.append(json.loads(body))
                return 200, {'data': [{'b64_json': 'iVBORw0KGgo='}]}
            return 404, {}
        self.manager = Server(manager)
        (d / 'radiance.conf').write_text(
            '[global]\nlora-dir = loras\n'
            '[model:krea2]\nuse = image\nlora-conf = lora.conf   # its stacks\n'
            '[model:qwen-image]\nuse = image\n'
            f'[manager]\nlisten = 0.0.0.0:{self.manager.port}\napi-keys-file = keys\n')

    def tearDown(self):
        self.manager.close()
        self.temp.cleanup()

    def tool(self, *args):
        r = subprocess.run([sys.executable, str(ROOT / 'scripts/lora-profile.py'), '--config', str(self.d / 'radiance.conf'),
                            *args], capture_output=True, text=True, timeout=60)
        self.assertNotIn(SECRET, r.stdout + r.stderr)
        return r

    def test_set_edits_lora_conf_in_place_and_renders_the_profile(self):
        r = self.tool('set', 'skye', 'skye=0.9', 'darkbrush=0.5', 'realism=0')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        text = self.lconf.read_text()
        # darkbrush was a lora-dir file, so it joined [krea2]; realism left the stack, not [krea2].
        self.assertIn('[krea2]\nskye = skye-v1-trigger.safetensors   # the character\n'
                      'realism = realism_engine_v3.safetensors\ndarkbrush = darkbrush.safetensors\n', text)
        self.assertIn('[krea2:skye]\nskye = 0.9\ndarkbrush = 0.5\n', text)
        self.assertIn('[krea2:default]\nrealism = 0.8\n', text)
        self.assertTrue(text.startswith('# krea2\'s LoRAs\n'))
        self.assertIn('[qwen-image]\nskye = qwen-skye.safetensors', text)
        self.assertEqual(len(self.renders), 1)
        self.assertEqual((self.renders[0]['model'], self.renders[0]['lora_profile']), ('krea2', 'skye'))
        self.assertIn('skye: ready in', r.stdout)

    def test_a_new_profile_is_appended(self):
        r = self.tool('set', 'night', 'skye=1', 'realism=0.4', '--no-build')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(self.lconf.read_text().endswith('[krea2:night]\nskye = 1\nrealism = 0.4\n'))
        self.assertIn('krea2-night route', r.stdout)
        self.assertEqual(self.manager.requests, [])

    def test_list_and_no_build_never_touch_the_manager(self):
        r = self.tool('list')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('skye:', r.stdout)
        self.assertIn('0.8    skye', r.stdout)
        r = self.tool('set', 'default', 'skye=1.1', '--no-build')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('[krea2:default]\nrealism = 0.8\nskye = 1.1\n', self.lconf.read_text())
        self.assertEqual(self.manager.requests, [])

    def test_an_ambiguous_or_unknown_adapter_is_refused_and_the_file_is_kept(self):
        before = self.lconf.read_text()
        r = self.tool('set', 'skye', 'safetensors=1', '--no-build')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('names 3 adapter files', r.stderr)
        r = self.tool('set', 'skye', 'nothing-like-it=1', '--no-build')
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(self.lconf.read_text(), before)

    def test_the_checked_in_configuration_names_lora_conf(self):
        r = subprocess.run([sys.executable, str(ROOT / 'scripts/lora-profile.py'), 'list'],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('skye:', r.stdout)
        self.assertIn('lora.conf', r.stdout)


if __name__ == '__main__':
    unittest.main()
