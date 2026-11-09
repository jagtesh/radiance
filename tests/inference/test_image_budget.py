import json
from pathlib import Path
import struct
import tempfile
import unittest

from inference_service.image_budget import reservation, tensor_estimate, MIB


class ImageBudgetTests(unittest.TestCase):
    def setup_policy(self, root):
        header = json.dumps({'a': {'dtype': 'F16', 'shape': [1024, 1024], 'data_offsets': [0, 2 * MIB]}}).encode()
        (root / 'a.safetensors').write_bytes(struct.pack('<Q', len(header)) + header)
        config = {'id': 'image', 'worker': {'default_lora_profile': 'base',
            'lora_profiles': {'base': [], 'on': [{'filename': 'a.safetensors', 'strength': 1}],
                              'off': [{'filename': 'a.safetensors', 'strength': 0}]}}}
        policy = {'image_workflows': {'image': {'baseline_peak_mib': 4000, 'baseline_no_lora': True,
                  'headroom_mib': 1536, 'lora_directory': str(root)}}}
        return policy, config

    def test_no_lora_zero_allowance_and_actual_precision_estimate(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy, config = self.setup_policy(Path(tmp))
            for name in ['base', 'off']:
                r = reservation(policy, config, name)
                self.assertEqual(r['reservation_mib'], 5536)
                self.assertEqual(r['lora_allowance_mib'], 0)
            r = reservation(policy, config, 'on')
            self.assertEqual(r['lora_tensors_mib'], 2)
            self.assertEqual(r['reservation_mib'], 6050)
            policy['image_workflows']['image']['lora_loaded_precision'] = 'F32'
            self.assertEqual(reservation(policy, config, 'on')['lora_tensors_mib'], 4)

    def test_required_loras_count_once_and_override_cannot_undercut(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy, config = self.setup_policy(Path(tmp))
            config['worker']['required_loras'] = [{'filename': 'a.safetensors', 'strength': 1}]
            self.assertEqual(reservation(policy, config, 'on')['lora_tensors_mib'], 2)
            self.assertEqual(reservation(policy, config, 'base')['lora_tensors_mib'], 2)
            workflow = policy['image_workflows']['image']
            workflow['lora_profiles'] = {'on': {'reservation_mib_override': 7000}}
            self.assertEqual(reservation(policy, config, 'on')['reservation_mib'], 7000)
            workflow['lora_profiles']['on']['reservation_mib_override'] = 6000
            with self.assertRaisesRegex(ValueError, 'undercut'):
                reservation(policy, config, 'on')
            workflow['baseline_no_lora'] = False
            with self.assertRaisesRegex(ValueError, 'double-counting'):
                reservation(policy, config, 'base')

    def test_fallback_is_explicit_and_missing_files_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'legacy.pt'
            path.write_bytes(b'legacy tensor file')
            with self.assertRaises(ValueError):
                tensor_estimate(path)
            self.assertEqual(tensor_estimate(path, file_fallback=True)['method'], 'file-size-fallback')
            with self.assertRaises(FileNotFoundError):
                tensor_estimate(Path(tmp) / 'absent')

    def test_pending_baseline_needs_explicit_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy, config = self.setup_policy(Path(tmp))
            workflow = policy['image_workflows']['image']
            workflow['baseline_peak_mib'] = None
            with self.assertRaisesRegex(ValueError, 'no measured baseline'):
                reservation(policy, config)
            workflow['reservation_mib_override'] = 7000
            self.assertEqual(reservation(policy, config)['reservation_mib'], 7000)

    def test_workload_tiers_bound_caps_and_reject_unmeasured_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy, config = self.setup_policy(Path(tmp))
            workflow = policy['image_workflows']['image']
            workflow['allocator_cap_mib'] = 9000
            workflow['baseline_by_max_pixels'] = [
                {'max_pixels': 512**2, 'peak_mib': 2000, 'allocator_cap_mib': 3000},
                {'max_pixels': 1024**2, 'peak_mib': 4000, 'allocator_cap_mib': 5000}]
            small = reservation(policy, config, 'base', 512**2)
            large = reservation(policy, config, 'base', 1024**2)
            self.assertEqual(small['reservation_mib'], 3536)
            self.assertEqual(small['allocator_cap_mib'], 3000)
            self.assertEqual(large['reservation_mib'], 5536)
            self.assertEqual(large['allocator_cap_mib'], 5000)
            with self.assertRaisesRegex(ValueError, 'dimensions exceed'):
                reservation(policy, config, 'base', 1536**2)

    def test_idle_startup_has_no_required_or_optional_loras(self):
        from inference_service.image_budget import idle_config
        with tempfile.TemporaryDirectory() as tmp:
            policy, config = self.setup_policy(Path(tmp))
            config['worker']['default_lora_profile'] = 'on'
            config['worker']['required_loras'] = [{'filename': 'a.safetensors', 'strength': 1}]
            idle = idle_config(config)
            self.assertEqual(reservation(policy, idle)['lora_allowance_mib'], 0)
            self.assertEqual(reservation(policy, config)['lora_tensors_mib'], 2)


if __name__ == '__main__':
    unittest.main()
