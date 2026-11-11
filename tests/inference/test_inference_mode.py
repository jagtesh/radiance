import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import tempfile
import unittest
from unittest.mock import patch

try:
    import yaml
except ImportError:
    raise unittest.SkipTest('PyYAML is required for the mode generator tests')

from support import ROOT
import radiance_profiles

spec = importlib.util.spec_from_file_location('inference_mode', ROOT / 'scripts/inference-mode.py')
inference_mode = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference_mode)


def copy_deployment(root):
    shutil.copytree(ROOT / 'deploy/llama-swap', root / 'deploy/llama-swap')
    # The checked-in policy names the production lease directory; nothing here launches.
    return root / 'deploy/llama-swap/gpu-policy.json'


class InferenceModeTest(unittest.TestCase):
    def render(self, root, mode, concurrency=None):
        with patch.object(inference_mode, 'ROOT', root):
            return inference_mode.render(mode, concurrency)

    def test_shared_disabled_native_has_no_gpu_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            copy_deployment(root)
            profile = {'id': 'qwen-image', 'kind': 'radiance',
                       'command': ['/fake/radiance', '--port', '{port}', '--served-model-name', 'qwen-image',
                                   '--disabled-model-reason', 'Unavailable'],
                       'environment': {'EXAMPLE': 'preserved'},
                       'dynamic_gpu_policy': '/nonexistent/policy.json'}
            (root / 'deploy/llama-swap/profiles/disabled.json').write_text(json.dumps(profile))
            mapping = root / 'deploy/llama-swap/model-profiles.json'
            names = json.loads(mapping.read_text())
            names['qwen-image'] = 'disabled.json'
            mapping.write_text(json.dumps(names))
            model = self.render(root, 'shared')['models']['qwen-image']
            self.assertEqual(shlex.split(model['cmd']),
                             ['/fake/radiance', '--port', '${PORT}', '--served-model-name', 'qwen-image',
                              '--disabled-model-reason', 'Unavailable'])
            self.assertEqual(model['env'], ['EXAMPLE=preserved'])

    def test_shared_launches_radiance_directly_and_preserves_routing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            policy_path = copy_deployment(root)
            original = yaml.safe_load((ROOT / 'deploy/llama-swap/config.yaml').read_text())
            rendered = self.render(root, 'shared')
            self.assertEqual(rendered['routing'], original['routing'])
            self.assertEqual(list(rendered['models']), list(original['models']))
            self.assertIn('^/admin/memory$', rendered['upstream']['ignorePaths'])
            policy = json.loads(policy_path.read_text())
            for name, model in rendered['models'].items():
                command = shlex.split(model['cmd'])
                self.assertEqual(command[0], str(ROOT / 'build/bin/radiance'), name)
                self.assertEqual(command[command.index('--port') + 1], '${PORT}', name)
                self.assertNotIn('--config', command, name)
                self.assertEqual({k: v for k, v in model.items() if k not in ('cmd', 'env', 'concurrencyLimit', 'filters')},
                                 {k: v for k, v in original['models'][name].items()
                                  if k not in ('cmd', 'env', 'concurrencyLimit', 'filters')}, name)
            for name in ('qwen-image', 'qwen-edit'):
                source = radiance_profiles.load(ROOT / 'deploy/llama-swap/profiles' / f'native-{name}.json')
                command = shlex.split(rendered['models'][name]['cmd'])
                self.assertEqual(command[-4:], ['--gpu-policy', str(policy_path),
                                                '--gpu-peak-mib', str(source['peak_vram_mib'])])
                self.assertEqual(rendered['models'][name]['env'], [f'RADIANCE_HOME={ROOT}/build/radiance_home'])
            for name, limit in policy['text_concurrency_limits'].items():
                model = rendered['models'][name]
                command = shlex.split(model['cmd'])
                self.assertEqual(command[-2:], ['--gpu-policy', str(ROOT / 'deploy/llama-swap/gpu-policy.json')])
                self.assertNotIn('--gpu-peak-mib', command)
                self.assertEqual(command[command.index('--max-num-seqs') + 1], str(limit))
                self.assertEqual(model['concurrencyLimit'], limit)
                self.assertNotIn('filters', model)

    def test_text_mode_keeps_only_text_models_with_overridden_concurrency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            copy_deployment(root)
            rendered = self.render(root, 'text', 4)
            self.assertEqual(set(rendered['models']), {'radiance-swift', 'radiance-qwen-amd'})
            self.assertEqual(rendered['routing']['router']['settings']['matrix']['sets'],
                             {'text-only': 'radiance-swift | radiance-qwen-amd'})
            for model in rendered['models'].values():
                command = shlex.split(model['cmd'])
                self.assertEqual(command[command.index('--max-num-seqs') + 1], '4')
                self.assertEqual(command[command.index('--max-queued-requests') + 1], '16')
                self.assertEqual(model['concurrencyLimit'], 4)
            with self.assertRaises(ValueError):
                self.render(root, 'text', 33)

    def test_checked_in_catalog_is_current(self):
        path, text = radiance_profiles.render_catalog()
        self.assertEqual(path.read_text(), text, 'run scripts/radiance_profiles.py sync')
        self.assertNotIn('python', text)


if __name__ == '__main__':
    unittest.main()
