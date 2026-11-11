import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inference_service.dynamic_budget import Budget, MIB, process_identity, rpc


class DynamicBudgetTests(unittest.TestCase):
    def make_budget(self, temporary):
        root = Path(temporary)
        device = root / 'device'
        device.mkdir()
        (device / 'mem_info_vram_total').write_text(str(32768 * MIB))
        (device / 'mem_info_vram_used').write_text(str(16000 * MIB))
        policy = root / 'policy.json'
        policy.write_text(json.dumps({'device': str(device), 'state_directory': str(root / 'state'),
            'safety_mib': 512, 'minimum_kv_mib': 1024, 'admission_timeout_seconds': 1,
            'image_peak_mib': {'small': 5120, 'large': 7168}}))
        return Budget(policy)

    def test_different_model_peaks_resize_shared_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            budget = self.make_budget(tmp)
            calls = []
            def rpc(port, body=None):
                if body is None:
                    return {'supported': True, 'kv_committed_bytes': 14000 * MIB, 'context_limit': 100000}
                calls.append(body)
                return {'kv_committed_bytes': body.get('kv_budget_mib', 14000) * MIB}
            state = [{'kind': 'text', 'ready': True, 'port': 1234, 'max_kv_mib': 14000, 'initial_images_mib': 0}]
            with patch('inference_service.dynamic_budget.rpc', rpc):
                budget.apply(state + [{'kind': 'image', 'peak_mib': budget.image_budget('small')}])
                budget.apply(state + [{'kind': 'image', 'peak_mib': budget.image_budget('large')}])
            self.assertEqual([item['kv_budget_mib'] for item in calls], [8880, 6832])
            self.assertTrue(all(item['evict_idle'] for item in calls))

    def test_image_first_virtual_max_subtracts_all_current_image_leases(self):
        with tempfile.TemporaryDirectory() as tmp:
            budget = self.make_budget(tmp)
            calls = []
            def rpc(port, body=None):
                if body is None:
                    return {'supported': True, 'kv_committed_bytes': 6500 * MIB}
                calls.append(body['kv_budget_mib'])
                return {'kv_committed_bytes': body['kv_budget_mib'] * MIB}
            text = {'kind': 'text', 'ready': True, 'port': 1234, 'max_kv_mib': 13156,
                    'initial_kv_mib': 6500, 'initial_images_mib': 6656, 'image_first_virtual_kv': True}
            with patch('inference_service.dynamic_budget.rpc', rpc):
                budget.apply([text, {'kind': 'image', 'peak_mib': 6656}])
                budget.apply([text])
            self.assertEqual(calls, [6500, 13156])
            text['max_kv_mib'] = 10000  # model ceiling below image-free ledger
            calls.clear()
            with patch('inference_service.dynamic_budget.rpc', rpc):
                budget.apply([text, {'kind': 'image', 'peak_mib': 6656}])
                budget.apply([text])
            self.assertEqual(calls, [6500, 10000])

    def test_image_first_opt_in_requires_boolean_text_and_policy(self):
        from inference_service.config import load
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'profile.json'
            for kind, value in [('radiance', 'true'), ('radiance', True), ('radiance-image', True)]:
                path.write_text(json.dumps({'id': 'model', 'kind': kind, 'command': ['model'],
                                            'peak_vram_mib': 6000, 'image_first_virtual_kv': value}))
                with self.assertRaisesRegex(ValueError, 'image_first_virtual_kv'):
                    load(path)
            self.make_budget(tmp)
            path.write_text(json.dumps({'id': 'model', 'kind': 'radiance', 'command': ['model'],
                                        'dynamic_gpu_policy': str(Path(tmp) / 'policy.json'),
                                        'image_first_virtual_kv': True}))
            self.assertTrue(load(path)['image_first_virtual_kv'])

    def test_unconfirmed_physical_release_and_unsupported_backend_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            budget = self.make_budget(tmp)
            state = [{'kind': 'text', 'ready': True, 'port': 1234, 'max_kv_mib': 14000, 'initial_images_mib': 0},
                     {'kind': 'image', 'peak_mib': 7000}]
            with patch('inference_service.dynamic_budget.rpc', return_value={'supported': False}):
                with self.assertRaises(RuntimeError):
                    budget.apply(state)
            with patch('inference_service.dynamic_budget.rpc', return_value={'supported': True, 'kv_committed_bytes': 14000 * MIB}):
                with self.assertRaises(RuntimeError):
                    budget.apply(state)

    def test_image_admission_refuses_a_text_startup_in_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            budget = self.make_budget(tmp)
            import os
            budget.state_path.write_text(json.dumps([{'pid': os.getpid(), 'identity': process_identity(os.getpid()),
                'kind': 'text', 'ready': False}]))
            with self.assertRaisesRegex(RuntimeError, 'text engine is starting'):
                with budget.lease({'id': 'small', 'kind': 'pytorch'}, 1234):
                    self.fail('startup race admitted an image')

    def test_failed_admission_removes_only_its_lease_and_cancels_drain(self):
        with tempfile.TemporaryDirectory() as tmp:
            budget = self.make_budget(tmp)
            import os
            existing = {'pid': os.getpid(), 'identity': process_identity(os.getpid()),
                'kind': 'text', 'ready': True, 'token': 'existing'}
            budget.state_path.write_text(json.dumps([existing]))
            with patch.object(budget, 'apply', side_effect=[RuntimeError('busy'), None]) as apply:
                with self.assertRaisesRegex(RuntimeError, 'busy'):
                    with budget.lease({'id': 'small', 'kind': 'pytorch'}, 1234):
                        self.fail('failed admission entered the worker')
            self.assertEqual(json.loads(budget.state_path.read_text()), [existing])
            self.assertFalse(apply.call_args.kwargs['wait'])

    def test_competing_control_operation_is_retried_without_treating_it_as_unsupported(self):
        import io
        import urllib.error
        busy = urllib.error.HTTPError('http://127.0.0.1', 409, 'busy', {},
            io.BytesIO(b'{"http_status":409,"error":"memory control already pending"}'))
        with patch('inference_service.dynamic_budget.urllib.request.urlopen',
                   side_effect=[busy, io.BytesIO(b'{"supported":true}')]) as urlopen:
            with patch('inference_service.dynamic_budget.time.sleep'):
                self.assertTrue(rpc(1234)['supported'])
            self.assertEqual(urlopen.call_count, 2)

    def test_profile_cannot_outgrow_its_current_policy_envelope(self):
        from inference_service.config import load
        with tempfile.TemporaryDirectory() as tmp:
            budget = self.make_budget(tmp)
            profile = Path(tmp) / 'profile.json'
            profile.write_text(json.dumps({'id': 'small', 'kind': 'pytorch',
                'dynamic_gpu_policy': str(Path(tmp) / 'policy.json'),
                'worker': {'command': ['python'], 'max_torch_vram_gib': 9}}))
            with self.assertRaisesRegex(ValueError, 'allocator cap exceeds'):
                load(profile)

    def test_dead_lease_is_removed_and_unknown_model_has_no_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            budget = self.make_budget(tmp)
            budget.state_path.write_text(json.dumps([{'pid': 99999999, 'identity': 'old'}]))
            with budget.locked() as state:
                self.assertEqual(state, [])
            with self.assertRaises(KeyError):
                budget.image_budget('unmeasured')
            self.assertIsNone(process_identity(99999999))

    def test_profile_admission_failure_restores_previous_reservation(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            budget = self.make_budget(tmp)
            lease = {'pid': os.getpid(), 'identity': process_identity(os.getpid()), 'token': 'image',
                     'kind': 'image', 'peak_mib': 6000, 'budget': {'original': True}}
            budget.state_path.write_text(json.dumps([lease]))
            with patch.object(budget, 'apply', side_effect=[RuntimeError('active references'), None]):
                with self.assertRaisesRegex(RuntimeError, 'active references'):
                    budget.switch_image('image', {'id': 'large'}, None)
            self.assertEqual(json.loads(budget.state_path.read_text()), [lease])


if __name__ == '__main__':
    unittest.main()
