"""Offline native-fixture serialization tests: no HTTP, child, or GPU execution."""
import contextlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load('native_serial_test_runner', 'run.py')
with mock.patch.dict(sys.modules, {'run': runner}):
    native = load('native_serial_under_test', 'native_serial.py')


class FakeClient:
    def __init__(self, snapshots):
        self.snapshots = iter(snapshots)

    def get(self, route):
        if route == '/server_info':
            self.current = next(self.snapshots)
            return {'server': {'in_flight': self.current.get('normal', 0),
                               'critic': {'in_flight': self.current.get('critic', 0)}}}
        if route == '/stats':
            return {'running': self.current.get('running', 0),
                    'waiting': self.current.get('waiting', 0), 'in_flight': 0,
                    'total_requests': self.current.get('requests', 10),
                    'kv_tokens_cached': self.current.get('cached', 41952)}
        raise AssertionError(route)


class FakeChild:
    def __init__(self, polls=(None, 0), wait_timeout=False):
        self.polls = iter(polls)
        self.returncode = None
        self.wait_timeout = wait_timeout
        self.terminate = mock.Mock()
        self.kill = mock.Mock()
        self.wait = mock.Mock(side_effect=self._wait)

    def poll(self):
        self.returncode = next(self.polls, self.returncode)
        return self.returncode

    def _wait(self, timeout=None):
        if self.wait_timeout and timeout is not None:
            raise subprocess.TimeoutExpired('fake-fixture', timeout)
        self.returncode = -9 if self.kill.called else -15
        return self.returncode


class NativeSerialTests(unittest.TestCase):
    @contextlib.contextmanager
    def setup_run(self, snapshots=({}, {}, {}), child=None, *, ticks=None):
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            root = Path(directory)
            out = root / 'result'
            fixture = root / 'fixture'
            fixture.write_bytes(b'offline fixture identity')
            child = child or FakeChild()
            popen = stack.enter_context(mock.patch.object(native.subprocess, 'Popen', return_value=child))
            stack.enter_context(mock.patch.object(native, 'Client', return_value=FakeClient(snapshots)))
            stack.enter_context(mock.patch.object(native, 'LOCK', root / 'lock'))
            flock = stack.enter_context(mock.patch.object(native.fcntl, 'flock'))
            stack.enter_context(mock.patch.object(native, 'ROOT', root))
            stack.enter_context(mock.patch.object(native.time, 'sleep'))
            stack.enter_context(mock.patch.object(native.time, 'monotonic',
                                                 side_effect=ticks, return_value=10.0))
            stack.enter_context(mock.patch.object(sys, 'argv', [
                'native_serial.py', '--out', str(out), '--timeout', '1', '--', str(fixture)]))
            yield out, fixture, child, popen, flock

    def receipt(self, out):
        return json.loads((out / 'receipt.json').read_text())

    def test_success_records_serial_interval_and_identity(self):
        with self.setup_run() as (out, fixture, child, popen, flock):
            self.assertEqual(native.main(), 0)
            receipt = self.receipt(out)
            self.assertTrue(receipt['valid_serial_interval'])
            self.assertEqual(receipt['cached_tokens_before_after'], [41952, 41952])
            self.assertEqual(receipt['inputs'], [{'path': str(fixture), 'sha256': runner.sha256(fixture)}])
            self.assertEqual(receipt['returncode'], 0)
            self.assertNotIn('error', receipt)
            self.assertEqual(popen.call_args.kwargs['cwd'], fixture.parent)
            self.assertEqual(popen.call_args.kwargs['env']['LD_LIBRARY_PATH'], '/opt/rocm/core-10.0/lib')
            self.assertNotIn('env', receipt)
            self.assertTrue(popen.call_args.kwargs['stdout'].closed)
            flock.assert_called_once_with(mock.ANY, native.fcntl.LOCK_EX | native.fcntl.LOCK_NB)
            child.terminate.assert_not_called()
            self.assertTrue((out / 'before-stats.json').exists())
            self.assertTrue((out / 'after-stats.json').exists())

    def test_busy_before_launch_refuses_normal_critic_and_queued_work(self):
        for key in ('normal', 'critic', 'running', 'waiting'):
            with self.subTest(key=key), self.setup_run(snapshots=({key: 1},)) as (out, _, _, popen, _):
                with self.assertRaisesRegex(RuntimeError, 'busy'):
                    native.main()
                popen.assert_not_called()
                self.assertFalse(out.exists())

    def test_contended_lock_never_checks_server_or_launches(self):
        with self.setup_run(snapshots=()) as (out, _, _, popen, flock):
            flock.side_effect = BlockingIOError('locked')
            with self.assertRaises(BlockingIOError):
                native.main()
            popen.assert_not_called()
            self.assertFalse(out.exists())

    def test_busy_during_child_terminates_and_invalidates_receipt(self):
        with self.setup_run(snapshots=({}, {'critic': 1}), child=FakeChild((None,))) as (out, _, child, _, _):
            with self.assertRaisesRegex(RuntimeError, 'busy'):
                native.main()
            self.assertFalse(self.receipt(out)['valid_serial_interval'])
            self.assertIn('busy', self.receipt(out)['error'])
            child.terminate.assert_called_once()
            child.wait.assert_called_once_with(timeout=5)

    def test_completed_external_request_during_poll_invalidates(self):
        with self.setup_run(snapshots=({}, {'requests': 11}), child=FakeChild((None,))) as (out, _, child, _, _):
            with self.assertRaisesRegex(RuntimeError, 'External request'):
                native.main()
            self.assertFalse(self.receipt(out)['valid_serial_interval'])
            child.terminate.assert_called_once()

    def test_external_request_between_last_poll_and_final_check_invalidates(self):
        with self.setup_run(snapshots=({}, {'requests': 11}), child=FakeChild((0,))) as (out, _, child, _, _):
            with self.assertRaisesRegex(RuntimeError, 'External request'):
                native.main()
            receipt = self.receipt(out)
            self.assertFalse(receipt['valid_serial_interval'])
            self.assertEqual(receipt['returncode'], 0)
            child.terminate.assert_not_called()

    def test_timeout_kills_child_that_ignores_termination(self):
        with self.setup_run(child=FakeChild((None,), wait_timeout=True), ticks=(0., 2., 3.)) as (out, _, child, _, _):
            with self.assertRaisesRegex(TimeoutError, 'time budget'):
                native.main()
            receipt = self.receipt(out)
            self.assertFalse(receipt['valid_serial_interval'])
            self.assertEqual(receipt['elapsed_s'], 3.)
            child.terminate.assert_called_once()
            child.kill.assert_called_once()
            self.assertEqual(child.wait.call_args_list, [mock.call(timeout=5), mock.call()])

    def test_exit_race_during_termination_still_reaps_and_receipts(self):
        with self.setup_run(snapshots=({}, {'requests': 11}), child=FakeChild((None,))) as (out, _, child, _, _):
            child.terminate.side_effect = ProcessLookupError('already exited')
            with self.assertRaisesRegex(RuntimeError, 'External request'):
                native.main()
            receipt = self.receipt(out)
            self.assertFalse(receipt['valid_serial_interval'])
            self.assertIn('External request', receipt['error'])
            self.assertNotIn('cleanup_error', receipt)
            child.wait.assert_called_once_with(timeout=5)
            child.kill.assert_not_called()

    def test_kill_failure_preserves_original_timeout_and_receipt(self):
        with self.setup_run(child=FakeChild((None,), wait_timeout=True), ticks=(0., 2., 3.)) as (out, _, child, _, _):
            child.kill.side_effect = OSError('kill unavailable')
            with self.assertRaisesRegex(TimeoutError, 'time budget'):
                native.main()
            receipt = self.receipt(out)
            self.assertFalse(receipt['valid_serial_interval'])
            self.assertIn('time budget', receipt['error'])
            self.assertEqual(receipt['cleanup_error'], 'kill unavailable')
            self.assertEqual(receipt['elapsed_s'], 3.)
            child.terminate.assert_called_once()
            child.kill.assert_called_once()
            child.wait.assert_called_once_with(timeout=5)

    def test_wait_failure_preserves_original_overlap_error_and_receipt(self):
        with self.setup_run(snapshots=({}, {'requests': 11}), child=FakeChild((None,))) as (out, _, child, _, _):
            child.wait.side_effect = OSError('reap unavailable')
            with self.assertRaisesRegex(RuntimeError, 'External request'):
                native.main()
            receipt = self.receipt(out)
            self.assertFalse(receipt['valid_serial_interval'])
            self.assertIn('External request', receipt['error'])
            self.assertEqual(receipt['cleanup_error'], 'reap unavailable')
            child.terminate.assert_called_once()
            child.wait.assert_called_once_with(timeout=5)

    def test_wait_failure_after_kill_preserves_original_timeout_and_receipt(self):
        with self.setup_run(child=FakeChild((None,)), ticks=(0., 2., 3.)) as (out, _, child, _, _):
            child.wait.side_effect = [subprocess.TimeoutExpired('fake-fixture', 5),
                                      OSError('reap after kill unavailable')]
            with self.assertRaisesRegex(TimeoutError, 'time budget'):
                native.main()
            receipt = self.receipt(out)
            self.assertFalse(receipt['valid_serial_interval'])
            self.assertIn('time budget', receipt['error'])
            self.assertEqual(receipt['cleanup_error'], 'reap after kill unavailable')
            child.kill.assert_called_once()
            self.assertEqual(child.wait.call_args_list, [mock.call(timeout=5), mock.call()])

    def test_spawn_error_writes_invalid_receipt(self):
        with self.setup_run() as (out, _, child, popen, _):
            popen.side_effect = OSError('fixture unavailable')
            with self.assertRaisesRegex(OSError, 'unavailable'):
                native.main()
            receipt = self.receipt(out)
            self.assertFalse(receipt['valid_serial_interval'])
            self.assertIn('unavailable', receipt['error'])
            self.assertNotIn('returncode', receipt)
            child.terminate.assert_not_called()

    def test_interrupt_during_poll_reaps_child_and_writes_receipt(self):
        with self.setup_run(child=FakeChild((None,))) as (out, _, child, _, _):
            native.Client.return_value.get = mock.Mock(side_effect=[
                {'server': {}}, {'total_requests': 10, 'kv_tokens_cached': 41952}, KeyboardInterrupt()])
            with self.assertRaises(KeyboardInterrupt):
                native.main()
            self.assertFalse(self.receipt(out)['valid_serial_interval'])
            self.assertIn('error', self.receipt(out))
            child.terminate.assert_called_once()

    def test_nonzero_child_status_is_propagated_even_for_serial_interval(self):
        with self.setup_run(snapshots=({}, {}), child=FakeChild((7,))) as (out, _, _, _, _):
            self.assertEqual(native.main(), 7)
            self.assertEqual(self.receipt(out)['returncode'], 7)
            self.assertTrue(self.receipt(out)['valid_serial_interval'])


if __name__ == '__main__':
    unittest.main()
