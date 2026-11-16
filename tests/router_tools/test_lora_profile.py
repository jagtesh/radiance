"""scripts/lora-profile.py finds the profiles file through radiance.conf (each model's
image-aux-config names it) and applies a change through the manager: it waits for each model that
reads the file to be idle, stops it (POST /manager/stop), and renders one picture with the profile
so the next start loads it. It used to read llama-swap's paths (audit 6.19)."""
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from fakes import ROOT, SECRET, Server, authorized


class LoraProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        d = self.d = Path(self.temp.name)
        (d / 'loras').mkdir()
        for name in ('skye-v1-trigger.safetensors', 'realism_engine_v3.safetensors', 'darkbrush.safetensors'):
            (d / 'loras' / name).write_bytes(b'')
        (d / 'profiles').mkdir()
        self.profiles = d / 'profiles/krea2.json'
        self.profiles.write_text(json.dumps({
            'default': [{'filename': 'realism_engine_v3.safetensors', 'strength': 0.8}],
            'skye': [{'filename': 'skye-v1-trigger.safetensors', 'strength': 0.8},
                     {'filename': 'realism_engine_v3.safetensors', 'strength': 1.2}]}, indent=2))
        (d / 'aux').mkdir()
        (d / 'aux/krea2.json').write_text(json.dumps({'endpoint': 'x', 'lora_profiles_file': '../profiles/krea2.json'}))
        (d / 'aux/qwen.json').write_text(json.dumps({'endpoint': 'y'}))
        (d / 'keys').write_text(SECRET + '\n')
        self.lock = threading.Lock()
        self.busy_polls = 2       # krea2 has a request in flight for the first status reads
        self.stopped = []
        self.renders = []

        def manager(srv, method, path, headers, body):
            if path.startswith('/manager/stop'):
                with self.lock:
                    self.stopped.append((path, self.busy_polls))
                return 200, {'ok': True}
            if not authorized(headers):
                return 401, {'error': {'message': 'a valid API key is required'}}
            if path == '/manager/status':
                with self.lock:
                    busy = self.busy_polls > 0
                    self.busy_polls -= 1
                return 200, {'workers': [{'model': 'krea2', 'state': 'ready', 'in_flight': 1 if busy else 0, 'held': 0},
                                         {'model': 'qwen-image', 'state': 'ready', 'in_flight': 3, 'held': 0}]}
            if path == '/v1/images/generations':
                self.renders.append(json.loads(body))
                return 200, {'data': [{'b64_json': 'iVBORw0KGgo='}]}
            return 404, {}
        self.manager = Server(manager)
        (d / 'radiance.conf').write_text(
            '[global]\nlora-dir = loras\n'
            '[model:krea2]\nuse = image\nimage-aux-config = aux/krea2.json   # its profiles\n'
            '[model:qwen-image]\nuse = image\nimage-aux-config = aux/qwen.json\n'
            f'[manager]\nlisten = 0.0.0.0:{self.manager.port}\napi-keys-file = keys\n')

    def tearDown(self):
        self.manager.close()
        self.temp.cleanup()

    def tool(self, *args):
        r = subprocess.run([sys.executable, str(ROOT / 'scripts/lora-profile.py'), '--config', str(self.d / 'radiance.conf'),
                            '--idle-poll-s', '0.05', *args], capture_output=True, text=True, timeout=60)
        self.assertNotIn(SECRET, r.stdout + r.stderr)
        return r

    def test_set_edits_the_file_radiance_conf_names_then_restarts_the_reader_when_idle_and_renders(self):
        r = self.tool('set', 'skye', 'skye-v1=0.9', 'darkbrush=0.5', 'realism=0')
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        profiles = json.loads(self.profiles.read_text())
        self.assertEqual(profiles['skye'], [{'filename': 'skye-v1-trigger.safetensors', 'strength': 0.9},
                                            {'filename': 'darkbrush.safetensors', 'strength': 0.5}])
        self.assertEqual(profiles['default'], [{'filename': 'realism_engine_v3.safetensors', 'strength': 0.8}])
        # Only krea2 reads the file; it was stopped once, after its request finished; qwen-image was not.
        self.assertEqual([p for p, _ in self.stopped], ['/manager/stop?model=krea2'])
        self.assertLessEqual(self.stopped[0][1], 0, 'stopped while a request was in flight')
        self.assertEqual(len(self.renders), 1)
        self.assertEqual((self.renders[0]['model'], self.renders[0]['lora_profile']), ('krea2', 'skye'))
        self.assertIn('skye: ready in', r.stdout)

    def test_list_and_no_build_never_touch_the_manager(self):
        r = self.tool('list')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('skye:', r.stdout)
        self.assertIn('0.8    skye-v1-trigger', r.stdout)
        r = self.tool('set', 'default', 'darkbrush=1.1', '--no-build')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(self.profiles.read_text())['default'][-1], {'filename': 'darkbrush.safetensors', 'strength': 1.1})
        self.assertEqual(self.manager.requests, [])

    def test_an_ambiguous_or_unknown_adapter_is_refused_and_the_file_is_kept(self):
        before = self.profiles.read_text()
        r = self.tool('set', 'skye', 'safetensors=1', '--no-build')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('names 3 adapter files', r.stderr)
        r = self.tool('set', 'skye', 'nothing-like-it=1', '--no-build')
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(self.profiles.read_text(), before)

    def test_the_checked_in_configuration_names_one_profiles_file_that_exists(self):
        r = subprocess.run([sys.executable, str(ROOT / 'scripts/lora-profile.py'), 'list'],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('skye:', r.stdout)
        self.assertIn('deploy/lora-profiles/krea2.json', r.stdout)


if __name__ == '__main__':
    unittest.main()
