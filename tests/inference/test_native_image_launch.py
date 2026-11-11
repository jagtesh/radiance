"""Native image launchers reuse GPU admission without a Python inference server."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from inference_service.config import load
from inference_service.dynamic_budget import Budget, MIB, process_identity, run_native_image


class NativeImageLaunchTests(unittest.TestCase):
    def test_retired_pytorch_configuration_is_rejected_explicitly(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'retired.json'
            path.write_text(json.dumps({'id': 'retired', 'kind': 'pytorch'}))
            with self.assertRaisesRegex(ValueError, 'PyTorch HTTP/pipe serving was retired'):
                load(path)

    def profile(self, root, **changes):
        data = {'id': 'native', 'kind': 'radiance-image', 'peak_vram_mib': 4096,
                'command': ['{root}/build/radiance', '--port', '{port}'],
                'environment': {'NATIVE_ROOT': '{root}'}}
        data.update(changes)
        path = Path(root) / 'profile.json'
        path.write_text(json.dumps(data))
        return path

    def budget(self, root):
        device = Path(root) / 'device'
        device.mkdir()
        (device / 'mem_info_vram_total').write_text(str(32768 * MIB))
        (device / 'mem_info_vram_used').write_text(str(16000 * MIB))
        path = Path(root) / 'policy.json'
        # Native envelopes do not use either legacy allocator table.
        path.write_text(json.dumps({'device': str(device), 'state_directory': str(Path(root) / 'state'),
            'safety_mib': 512, 'minimum_kv_mib': 1024, 'admission_timeout_seconds': 1,
            'image_workflows': {}}))
        return path, Budget(path)

    def test_native_profile_requires_no_python_worker_or_queue(self):
        with tempfile.TemporaryDirectory() as root:
            policy, _ = self.budget(root)
            profile = load(self.profile(root, dynamic_gpu_policy=str(policy)))
            self.assertEqual(profile['kind'], 'radiance-image')
            self.assertEqual(profile['peak_vram_mib'], 4096)

    def test_invalid_commands_reservations_and_environment_fail_before_launch(self):
        with tempfile.TemporaryDirectory() as root:
            for changes in ({'command': []}, {'command': 'radiance'}, {'command': [None]},
                            {'command': ['']}, {'peak_vram_mib': True}, {'peak_vram_mib': 0},
                            {'peak_vram_mib': 1.5}, {'environment': {'A': 12}},
                            {'environment': {'A=B': 'value'}}):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    load(self.profile(root, **changes))
            with self.assertRaises(KeyError):
                load(self.profile(root, command=['native', '{unknown}']))

    def test_fixed_native_envelope_shrinks_and_restores_text_cache(self):
        import os
        with tempfile.TemporaryDirectory() as root:
            policy, budget = self.budget(root)
            profile = load(self.profile(root, dynamic_gpu_policy=str(policy)))
            text = {'pid': os.getpid(), 'identity': process_identity(os.getpid()), 'token': 'text',
                    'kind': 'text', 'ready': True, 'port': 1234, 'max_kv_mib': 14000,
                    'initial_images_mib': 0}
            budget.state_path.write_text(json.dumps([text]))
            targets = []
            def rpc(port, body=None):
                if body is None:
                    return {'supported': True, 'kv_committed_bytes': 0}
                targets.append(body['kv_budget_mib'])
                return {'kv_committed_bytes': body['kv_budget_mib'] * MIB}
            with patch('inference_service.dynamic_budget.rpc', rpc), \
                 patch('inference_service.gpu_budget.resident_client_memory', return_value=0):
                with budget.lease(profile, 5800) as lease:
                    self.assertEqual(lease['kind'], 'image')
                    self.assertEqual(lease['peak_mib'], 4096)
                    self.assertEqual(lease['budget']['method'], 'native-fixed-envelope')
                    self.assertEqual(len(json.loads(budget.state_path.read_text())), 2)
                self.assertEqual(json.loads(budget.state_path.read_text()), [text])
            self.assertEqual(targets, [9904, 14000])

    def test_supervisor_reaps_before_confirming_private_vram_release(self):
        events = []
        process = Mock(pid=777)
        process.poll.side_effect = [None, 0]
        process.wait.side_effect = lambda **kwargs: events.append('reap') or 0
        def resident(device, pids):
            self.assertIn(777, pids)
            events.append('gpu')
            return MIB if events.count('gpu') == 1 else 0
        with patch('inference_service.dynamic_budget.subprocess.Popen', return_value=process), \
             patch('inference_service.dynamic_budget.descendants', return_value={777}), \
             patch('inference_service.gpu_budget.resident_client_memory', side_effect=resident), \
             patch('inference_service.dynamic_budget.time.sleep'):
            self.assertEqual(run_native_image(['native'], {}, Mock(device=Path('/sys/device'))), 0)
        self.assertEqual(events, ['reap', 'reap', 'gpu', 'gpu'])

    def test_no_policy_execs_native_command_directly(self):
        from inference_service.__main__ import main
        class Executed(Exception):
            pass
        with tempfile.TemporaryDirectory() as root:
            profile = self.profile(root)
            with patch('sys.argv', ['launcher', '--config', str(profile), '--port', '5899']), \
                 patch('inference_service.__main__.os.chdir'), \
                 patch('inference_service.__main__.os.execvpe', side_effect=Executed) as execute:
                with self.assertRaises(Executed):
                    main()
            executable, command, env = execute.call_args.args
            self.assertEqual(executable, command[0])
            self.assertEqual(command[-1], '5899')
            self.assertEqual(env['NATIVE_ROOT'], str(Path(__file__).resolve().parents[2]))


if __name__ == '__main__':
    unittest.main()
