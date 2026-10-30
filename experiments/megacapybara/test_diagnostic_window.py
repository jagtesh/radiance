"""Offline declaration and recovery checks; never contact services or launch children."""
import contextlib
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


with mock.patch.dict(sys.modules, {
        'run': load('window_test_run', 'run.py'),
        'first_rejection_report': load('window_test_report', 'first_rejection_report.py')}):
    window = load('diagnostic_window_under_test', 'diagnostic_window.py')


def graph():
    return {'model': {'max_seqs': 2, 'tp': 1}, 'counts': {'ops': 1}, 'ops': [{
        'index': 7, 'op': 'gemm_nt_q', 'geometry': 'N=5120 K=17408',
        'range_lo': 1, 'range_hi': 8, 'issued': True,
        'weights': [{'name': 'blk.0.ffn_down.weight', 'shape': [5120, 17408]}],
        'bands': [{'hi': 8, 'device': {'kernel': 'gemm_mxfp4a8_gemv'},
                   'host': {'kernel': 'host_gemm'},
                   'device_considered': [{'kernel': 'unused'}]}]}]}


class DeclarationTests(unittest.TestCase):
    def test_issued_history_and_unselected_candidates_do_not_change_signature(self):
        original = graph()
        cold = copy.deepcopy(original)
        cold['ops'][0]['issued'] = False
        cold['ops'][0]['bands'][0]['device_considered'] = []
        self.assertEqual(window.declaration_signature(original), window.declaration_signature(cold))

    def test_model_and_count_changes_are_detected(self):
        for field in ('model', 'counts'):
            with self.subTest(field=field):
                original = graph()
                changed = copy.deepcopy(original)
                changed[field] = {'changed': True}
                self.assertNotEqual(window.declaration_signature(original), window.declaration_signature(changed))

    def test_device_and_host_winner_changes_are_detected(self):
        for backend in ('device', 'host'):
            with self.subTest(backend=backend):
                original = graph()
                changed = copy.deepcopy(original)
                changed['ops'][0]['bands'][0][backend]['kernel'] = 'different'
                self.assertNotEqual(window.declaration_signature(original), window.declaration_signature(changed))

    def test_weight_geometry_and_band_bound_changes_are_detected(self):
        for field in ('weight', 'geometry', 'band'):
            with self.subTest(field=field):
                original = graph()
                changed = copy.deepcopy(original)
                if field == 'weight':
                    changed['ops'][0]['weights'][0]['name'] = 'blk.1.ffn_down.weight'
                elif field == 'geometry':
                    changed['ops'][0]['geometry'] = 'N=5120 K=5120'
                else:
                    changed['ops'][0]['bands'][0]['hi'] = 16
                self.assertNotEqual(window.declaration_signature(original), window.declaration_signature(changed))

    def test_absent_backend_winner_is_supported(self):
        original = graph()
        original['ops'][0]['bands'][0]['host'] = None
        self.assertIsNone(window.declaration_signature(original)['ops'][0]['bands'][0]['host'])


class RecoveryTests(unittest.TestCase):
    @contextlib.contextmanager
    def setup_window(self, *, candidate_alive=False):
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            root = Path(directory)
            profile = root / 'deploy/llama-swap/profiles/radiance-swift-with-critic.json'
            profile.parent.mkdir(parents=True)
            profile.write_text(json.dumps({'command': ['{root}/bin/radiance', '--port', '{port}']}))
            out = root / 'result'
            child = mock.Mock(pid=123)
            child.poll.side_effect = [None, None if candidate_alive else -15]
            child.terminate.side_effect = OSError('cleanup failed')
            service = stack.enter_context(mock.patch.object(window, 'service'))
            router = stack.enter_context(mock.patch.object(window, 'router_load', return_value={'status': 200}))
            signals = stack.enter_context(mock.patch.object(window.signal, 'signal'))
            stack.enter_context(mock.patch.object(window.os, 'umask'))
            stack.enter_context(mock.patch.object(window.fcntl, 'flock'))
            stack.enter_context(mock.patch.object(window.socket, 'socket'))
            stack.enter_context(mock.patch.object(window, 'Client'))
            stack.enter_context(mock.patch.object(window, 'ROOT', root))
            stack.enter_context(mock.patch.object(window, 'BUILD', root / 'build'))
            stack.enter_context(mock.patch.object(window, 'PINNED', {}))
            stack.enter_context(mock.patch.object(window, 'LOCK', root / 'lock'))
            stack.enter_context(mock.patch.object(window, 'sha256', return_value='fixture-hash'))
            stack.enter_context(mock.patch.object(window, 'idle', return_value=({}, {'kv_tokens_cached': 41952})))
            stack.enter_context(mock.patch.object(window.subprocess, 'check_output', return_value='active\n'))
            stack.enter_context(mock.patch.object(window.subprocess, 'run', return_value=mock.Mock(returncode=1)))
            stack.enter_context(mock.patch.object(window.subprocess, 'Popen', return_value=child))
            stack.enter_context(mock.patch.object(window, 'ready', side_effect=[RuntimeError('startup failed'), None]))
            measure = stack.enter_context(mock.patch.object(window, 'measure'))
            stack.enter_context(mock.patch.object(sys, 'argv', ['diagnostic_window.py', '--out', str(out), '--allow-service-stop']))
            stack.enter_context(mock.patch('builtins.print'))

            def snapshot(client, destination):
                identity = {'resident_processes': [{'mapped_executable_sha256': 'production-exe',
                                                    'plugins': [{'path': '/production/plugin.so', 'disk_sha256': 'production-plugin'}]}]}
                window.write_json(destination / 'identity.json', identity)
                declaration = graph()
                declaration['ops'][0]['issued'] = destination.name == 'live-before'
                window.write_json(destination / 'graph.json', declaration)

            stack.enter_context(mock.patch.object(window, 'snapshot', side_effect=snapshot))
            yield out, child, service, router, signals, measure

    def test_cleanup_failure_does_not_skip_restoration_or_mask_original_error(self):
        with self.setup_window() as (out, child, service, router, signals, measure):
            with self.assertRaisesRegex(RuntimeError, 'startup failed'):
                window.main()
            self.assertEqual(service.call_args_list, [mock.call('stop', out), mock.call('start', out)])
            router.assert_called_once()
            measure.assert_called_once()
            receipt = json.loads((out / 'window-receipt.json').read_text())
            self.assertTrue(receipt['restored'])
            self.assertIn('startup failed', receipt['error'])
            self.assertIn('cleanup failed', receipt['cleanup_error'])
            self.assertNotIn('restore_error', receipt)
            for sig in (window.signal.SIGINT, window.signal.SIGTERM):
                self.assertIn(mock.call(sig, window.signal.SIG_IGN), signals.call_args_list)

    def test_live_candidate_restarts_router_but_refuses_model_reload(self):
        with self.setup_window(candidate_alive=True) as (out, _, service, router, _, measure):
            with self.assertRaisesRegex(RuntimeError, 'candidate still alive'):
                window.main()
            service.assert_has_calls([mock.call('stop', out), mock.call('start', out)])
            router.assert_not_called()
            measure.assert_not_called()
            receipt = json.loads((out / 'window-receipt.json').read_text())
            self.assertFalse(receipt['restored'])
            self.assertIn('startup failed', receipt['error'])
            self.assertIn('candidate still alive', receipt['restore_error'])

    def test_restore_failure_still_writes_recovery_receipt(self):
        with self.setup_window() as (out, _, service, _, _, _):
            service.side_effect = [None, RuntimeError('restart failed')]
            with self.assertRaisesRegex(RuntimeError, 'restart failed'):
                window.main()
            receipt = json.loads((out / 'window-receipt.json').read_text())
            self.assertFalse(receipt['restored'])
            self.assertIn('cleanup failed', receipt['cleanup_error'])
            self.assertIn('startup failed', receipt['error'])
            self.assertIn('restart failed', receipt['restore_error'])


if __name__ == '__main__':
    unittest.main()
