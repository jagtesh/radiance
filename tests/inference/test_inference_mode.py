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
    def render(self, root, mode, concurrency=None, manager='off'):
        with patch.object(inference_mode, 'ROOT', root):
            return inference_mode.render(mode, concurrency, manager)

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
            # The rollback (mem-manager off) restores the exclusive matrix.
            self.assertEqual(rendered['routing']['router']['settings']['matrix']['sets'], inference_mode.LEGACY_SETS)
            self.assertEqual(rendered['routing']['router']['settings']['matrix']['evict_costs'],
                             original['routing']['router']['settings']['matrix']['evict_costs'])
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
            for name in ('qwen-image',):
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
                # Per-ID parameter sets (the fixed-sampling Swift IDs) stay; the critic's
                # request_class route goes with --critic-concurrency 0.
                by_id = (model.get('filters') or {}).get('setParamsByID') or {}
                self.assertFalse([k for k, v in by_id.items() if 'request_class' in v], name)
                self.assertEqual(by_id, {k: v for k, v in ((original['models'][name].get('filters') or {})
                                                            .get('setParamsByID') or {}).items()
                                         if 'request_class' not in v}, name)

    def test_shared_with_the_memory_manager_is_one_coresident_set_and_engine_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            copy_deployment(root)
            rendered = self.render(root, 'shared', manager='on')
            names = list(rendered['models'])
            self.assertEqual(rendered['routing']['router']['settings']['matrix']['sets'],
                             {'co-resident': ' & '.join(names)})
            self.assertIn('^/admin/mem', rendered['upstream']['ignorePaths'])
            self.assertIn('^/admin/memory$', rendered['upstream']['ignorePaths'])
            waiting = radiance_profiles.option([], '--max-waiting-requests', 32)
            for name, model in rendered['models'].items():
                command = shlex.split(model['cmd'])
                self.assertFalse(set(radiance_profiles.DERIVED_FLAGS) & set(command), name)
                served = command[command.index('--served-model-name') + 1]
                queued = radiance_profiles.option(command, '--max-queued-requests', 0, served)
                if not queued:
                    queued = 8 * radiance_profiles.option(command, '--max-num-seqs', 256, served)
                self.assertEqual(model['concurrencyLimit'], queued + waiting, name)
            swift = shlex.split(rendered['models']['radiance-swift']['cmd'])
            self.assertEqual(swift[swift.index('--max-num-seqs') + 1], '12')
            self.assertEqual(swift[swift.index('--max-queued-requests') + 1], '24')
            self.assertEqual(rendered['models']['radiance-swift']['concurrencyLimit'], 24 + waiting)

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
