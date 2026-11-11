import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('inference_mode', ROOT / 'scripts/inference-mode.py')
inference_mode = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference_mode)


class InferenceModeTest(unittest.TestCase):
    def test_shared_disabled_native_has_no_gpu_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT / 'deploy/llama-swap', root / 'deploy/llama-swap')
            config_path = root / 'deploy/llama-swap/config.yaml'
            config = yaml.safe_load(config_path.read_text())
            source = root / 'disabled.json'
            profile = {'id': 'qwen-image', 'kind': 'radiance',
                       'command': ['/fake/radiance', '--served-model-name', 'qwen-image',
                                   '--disabled-model-reason', 'Unavailable'],
                       'environment': {'EXAMPLE': 'preserved'}}
            source.write_text(json.dumps(profile))
            config['models']['qwen-image']['cmd'] = f'python -m inference_service --config {source} --port ${{PORT}}'
            config_path.write_text(yaml.safe_dump(config))
            with patch.object(inference_mode, 'ROOT', root):
                rendered = inference_mode.render('shared', None)
            command = shlex.split(rendered['models']['qwen-image']['cmd'])
            generated = json.loads(Path(command[command.index('--config') + 1]).read_text())
            self.assertEqual(generated, profile)
            self.assertNotIn('dynamic_gpu_policy', generated)
            self.assertNotIn('shared_gpu_memory', generated)

    def test_shared_preserves_native_profiles_and_routing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(ROOT / 'deploy/llama-swap', root / 'deploy/llama-swap')
            original = yaml.safe_load((ROOT / 'deploy/llama-swap/config.yaml').read_text())
            with patch.object(inference_mode, 'ROOT', root):
                rendered = inference_mode.render('shared', None)
            self.assertEqual(rendered['routing']['router']['settings']['matrix']['sets'],
                             original['routing']['router']['settings']['matrix']['sets'])
            for name in ('qwen-image', 'qwen-edit'):
                source_command = shlex.split(original['models'][name]['cmd'])
                source = json.loads(Path(source_command[source_command.index('--config') + 1]).read_text())
                generated_command = shlex.split(rendered['models'][name]['cmd'])
                generated = json.loads(Path(generated_command[generated_command.index('--config') + 1]).read_text())
                source['dynamic_gpu_policy'] = str(root / 'deploy/llama-swap/gpu-policy.json')
                self.assertEqual(generated, source)


if __name__ == '__main__':
    unittest.main()
