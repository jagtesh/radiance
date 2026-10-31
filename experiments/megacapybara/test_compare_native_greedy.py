"""Evidence-validation tests using synthetic records, not inference results."""
import json
from pathlib import Path
import tempfile
import unittest

from compare_native_greedy import compare, load_run, validate_capture


class NativeGreedyEvidenceTests(unittest.TestCase):
    def rows(self):
        return [dict(schema_version=1, phase='hello', token_id=t,
                     native_generated_ordinal=i, ordinal_in_phase=i, slot=0,
                     conv_address=100, job_address=200, frame_names=['Engine::handle'])
                for i, t in enumerate((37, 91, 99), 1)]

    def run_record(self):
        return dict(model=dict(sha256='1' * 64, bytes=123), config=dict(kv='16/16'),
                    engine_sha256='2' * 64, request=dict(temperature=0, seed=42, messages=['test']),
                    response=dict(usage=dict(prompt_tokens=12),
                                  choices=[dict(finish_reason='stop', message=dict(content='test'))]),
                    tokens=[37, 91, 99])

    def test_complete_capture(self):
        self.assertEqual(validate_capture(self.rows(), 'hello', 3), [37, 91, 99])

    def test_missing_row_fails(self):
        with self.assertRaisesRegex(ValueError, 'row count'):
            validate_capture(self.rows()[:-1], 'hello', 3)

    def test_duplicate_or_reordered_ordinal_fails(self):
        for field in ('native_generated_ordinal', 'ordinal_in_phase'):
            rows = self.rows()
            rows[1][field] = 1
            with self.assertRaisesRegex(ValueError, 'ordinal'):
                validate_capture(rows, 'hello', 3)

    def test_mixed_conversation_fails(self):
        rows = self.rows()
        rows[1]['job_address'] = 300
        with self.assertRaisesRegex(ValueError, 'Mixed conversations'):
            validate_capture(rows, 'hello', 3)

    def test_invalid_token_type_fails(self):
        rows = self.rows()
        rows[0]['token_id'] = True
        with self.assertRaisesRegex(ValueError, 'integer token field'):
            validate_capture(rows, 'hello', 3)

    def test_equal_tokens(self):
        self.assertTrue(compare(self.run_record(), self.run_record())['exact_token_match'])

    def test_mismatch_is_explicit(self):
        a, b = self.run_record(), self.run_record()
        b['tokens'][1] = 92
        result = compare(a, b)
        self.assertFalse(result['exact_token_match'])
        self.assertEqual(result['first_mismatch_ordinal'], 2)

    def test_different_checkpoint_and_request_fail(self):
        for mutate in (lambda r: r['model'].update(sha256='3' * 64),
                       lambda r: r['request'].update(seed=43),
                       lambda r: r['config'].update(kv='8/8')):
            a, b = self.run_record(), self.run_record()
            mutate(b)
            with self.assertRaises(ValueError):
                compare(a, b)

    def write_run(self, directory):
        receipt = dict(actual_inference=True, passed=True, returncode=0,
                       runtime801_caught=False, stop_reason='API gates finished',
                       engine_sha256='2' * 64, engine_sha256_after='2' * 64,
                       isolated_engine_sha256_after='2' * 64,
                       model=dict(path='/tmp/synthetic-parity-unit.mcapy', bytes=123, sha256='1' * 64),
                       command=['engine', '--model', '/tmp/synthetic-parity-unit.mcapy',
                                '--activations', 'fp8', '--kv-mode', '16/16', '--max-context', '4096',
                                '--max-concurrency', '1'])
        records = {'receipt.json': receipt,
                   'token-observer-install.json': dict(schema_version=1, installed=True, record_only=True,
                                                       executable_sha256='2' * 64,
                                                       installed_before_api_requests=True),
                   'hello-request.json': dict(temperature=0, seed=42),
                   'hello-response.json': dict(usage=dict(prompt_tokens=12, completion_tokens=3),
                                              choices=[dict(finish_reason='stop', message=dict(content='test'))])}
        for name, content in records.items():
            (directory / name).write_text(json.dumps(content))
        (directory / 'accepted-tokens.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in self.rows()))

    def test_error_marker_and_sampled_request_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            self.write_run(directory)
            self.assertEqual(load_run(directory, 'hello', 'accepted-tokens.jsonl',
                                      'token-observer-install.json')['tokens'], [37, 91, 99])
            error = directory / 'token-observer-error.json'
            error.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'observer reported'):
                load_run(directory, 'hello', 'accepted-tokens.jsonl', 'token-observer-install.json')
            error.unlink()
            (directory / 'hello-request.json').write_text(json.dumps(dict(temperature=.7)))
            with self.assertRaisesRegex(ValueError, 'temperature zero'):
                load_run(directory, 'hello', 'accepted-tokens.jsonl', 'token-observer-install.json')

    def test_incomplete_install_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            self.write_run(directory)
            (directory / 'token-observer-install.json').write_text(json.dumps(
                dict(schema_version=1, installed=True, installed_before_api_requests=False)))
            with self.assertRaisesRegex(ValueError, 'coverage'):
                load_run(directory, 'hello', 'accepted-tokens.jsonl', 'token-observer-install.json')

    def test_failed_or_unfinished_cleanup_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for field, value in (('passed', False), ('returncode', 1),
                                 ('runtime801_caught', True), ('stop_reason', 'bounded deadline')):
                self.write_run(directory)
                path = directory / 'receipt.json'
                receipt = json.loads(path.read_text()); receipt[field] = value
                path.write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError, 'cleanup gates'):
                    load_run(directory, 'hello', 'accepted-tokens.jsonl', 'token-observer-install.json')

    def test_missing_or_changed_final_engine_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for field in ('engine_sha256_after', 'isolated_engine_sha256_after'):
                for value in (None, '3' * 64):
                    self.write_run(directory)
                    path = directory / 'receipt.json'
                    receipt = json.loads(path.read_text()); receipt[field] = value
                    path.write_text(json.dumps(receipt))
                    with self.assertRaisesRegex(ValueError, 'final engine identity'):
                        load_run(directory, 'hello', 'accepted-tokens.jsonl', 'token-observer-install.json')

    def test_warmup_override_requires_unchanged_context_and_history_reset(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp); self.write_run(directory)
            path = directory / 'receipt.json'
            receipt = json.loads(path.read_text()); receipt['warmup_context_override_requested'] = 1024
            path.write_text(json.dumps(receipt))
            override = dict(before=4096, after=1024, normal_forget_completed=True,
                            settings_context_before=4096, settings_context_after=4096,
                            settings_context_after_forget=4096,
                            engine_snapshot_sha256_before='4' * 64, engine_snapshot_sha256_after='4' * 64,
                            settings_snapshot_sha256_before='5' * 64, settings_snapshot_sha256_after='5' * 64)
            override_path = directory / 'warmup-override.json'
            override_path.write_text(json.dumps(override))
            self.assertEqual(load_run(directory, 'hello', 'accepted-tokens.jsonl',
                                      'token-observer-install.json')['tokens'], [37, 91, 99])
            for field, value in (('normal_forget_completed', False),
                                 ('settings_context_after_forget', 1024),
                                 ('engine_snapshot_sha256_after', '6' * 64)):
                override_path.write_text(json.dumps({**override, field: value}))
                with self.assertRaises(ValueError):
                    load_run(directory, 'hello', 'accepted-tokens.jsonl', 'token-observer-install.json')


if __name__ == '__main__':
    unittest.main()
