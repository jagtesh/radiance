"""Offline checks for route attribution and invalid-interval rejection."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location('megacapybara_run', Path(__file__).with_name('run.py'))
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


class FakeClient:
    def __init__(self, *, other_request=False, completion_tokens=3, tool=False):
        self.stats_reads = 0
        self.metrics_reads = 0
        self.other_request = other_request
        self.completion_tokens = completion_tokens
        self.tool = tool

    def get(self, route, body=None, text=False):
        if route == '/server_info':
            return {'server': {'in_flight': 0, 'critic': {'in_flight': 0}}}
        if route == '/stats':
            self.stats_reads += 1
            return {'running': 0, 'waiting': 0, 'in_flight': 0, 'uptime_s': 100,
                    'total_requests': 10 if self.stats_reads == 1 else 11 + int(self.other_request)}
        if route == '/metrics':
            self.metrics_reads += 1
            factor = self.metrics_reads - 1
            return '\n'.join(f'{key}{{model="test"}} {factor}' for key in run.COUNTERS)
        if route == '/v1/chat/completions':
            return {'choices': [{'finish_reason': 'length', 'message': {}}],
                    'timings': {'predicted_n': 3, 'predicted_ms': 20, 'total_ms': 30,
                                'draft_n': 7, 'draft_n_accepted': 2},
                    'usage': {'completion_tokens': self.completion_tokens}}
        raise AssertionError(route)


class DrainingClient(FakeClient):
    def __init__(self, *, busy_reads=2, other_request=False, http_error=False):
        super().__init__(other_request=other_request)
        self.busy_reads = busy_reads
        self.http_error = http_error
        self.responded = False
        self.routes = []

    def get(self, route, body=None, text=False):
        self.routes.append(route)
        if route == '/server_info' and self.responded and self.http_error:
            raise RuntimeError('/server_info: HTTP 503: unavailable')
        value = super().get(route, body, text)
        if route == '/v1/chat/completions':
            self.responded = True
        if route == '/stats' and 1 < self.stats_reads <= self.busy_reads + 1:
            value['running'] = 1
        return value


class RunnerTests(unittest.TestCase):
    def test_missing_counter_is_not_zero(self):
        with self.assertRaisesRegex(ValueError, 'Missing metric'):
            run.parse_metrics('radiance:decode_tokens_total 10\n')

    def test_routes_count_winner_not_considered_candidate(self):
        graph = {'model': {'max_seqs': 2}, 'ops': [{
            'op': 'gemm_nt_q', 'index': 18, 'geometry': 'N=34816 K=5120',
            'issued': True, 'range_lo': 1, 'range_hi': 2048, 'count': 64,
            'weights': [{'name': 'blk.0.ffn_gate_up.weight'}],
            'bands': [{'hi': 8, 'device': {'kernel': 'gemm_mxfp4a8_gemv'},
                       'device_considered': [{'kernel': 'gemm_mxfp4a8_gated'}]}]}]}
        result = run.route_summary(graph, 8)
        self.assertEqual(result['selected_kernel_counts_at_verify_rows'], {'gemm_mxfp4a8_gemv': 64})
        self.assertEqual(result['fused_ops'], [])
        self.assertTrue(result['e1_decision'].startswith('no_fused_op'))

    def test_concurrent_request_excludes_interval(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, 'Concurrent request'):
                run.measure(FakeClient(other_request=True), {}, Path(directory) / 'case')
            self.assertFalse((Path(directory) / 'case/result.json').exists())

    def test_post_response_busy_drains_before_metrics_without_changing_generation_rate(self):
        client = DrainingClient()
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(run.time, 'monotonic', side_effect=[0., .02, 1., 1.02, 1.04]), \
                mock.patch.object(run.time, 'sleep') as sleep:
            result = run.measure(client, {}, Path(directory) / 'case')
        self.assertEqual(client.stats_reads, 4)
        self.assertEqual(client.metrics_reads, 2)
        self.assertEqual(client.routes[-2:], ['/stats', '/metrics'])
        self.assertEqual(sleep.call_args_list, [mock.call(.02), mock.call(.02)])
        self.assertEqual(result['generation_tps'], 100)
        self.assertEqual(result['elapsed_client_s'], .02)
        self.assertAlmostEqual(result['request_tps_server'], 100)

    def test_persistent_post_response_busy_times_out_without_result(self):
        client = DrainingClient(busy_reads=100)
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(run.time, 'monotonic', side_effect=[0., .02, 1., 1.02, 6.]), \
                mock.patch.object(run.time, 'sleep') as sleep:
            out = Path(directory) / 'case'
            with self.assertRaisesRegex(RuntimeError, 'busy'):
                run.measure(client, {}, out)
            self.assertFalse((out / 'result.json').exists())
            self.assertTrue((out / 'response.json').exists())
            self.assertEqual(client.metrics_reads, 1)
            sleep.assert_called_once_with(.02)

    def test_foreign_request_after_transient_busy_still_excludes_interval(self):
        client = DrainingClient(busy_reads=1, other_request=True)
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(run.time, 'monotonic', side_effect=[0., .02, 1., 1.02]), \
                mock.patch.object(run.time, 'sleep'):
            out = Path(directory) / 'case'
            with self.assertRaisesRegex(RuntimeError, 'Concurrent request'):
                run.measure(client, {}, out)
            self.assertEqual(client.stats_reads, 3)
            self.assertEqual(client.metrics_reads, 2)
            self.assertFalse((out / 'result.json').exists())

    def test_post_response_http_runtime_error_retries_only_until_deadline(self):
        client = DrainingClient(http_error=True)
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(run.time, 'monotonic', side_effect=[0., .02, 1., 1.02, 6.]), \
                mock.patch.object(run.time, 'sleep') as sleep:
            out = Path(directory) / 'case'
            with self.assertRaisesRegex(RuntimeError, 'HTTP 503'):
                run.measure(client, {}, out)
            self.assertEqual(client.metrics_reads, 1)
            self.assertFalse((out / 'result.json').exists())
            sleep.assert_called_once_with(.02)

    def test_pre_request_busy_is_not_retried(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(run, 'idle', side_effect=RuntimeError('Resident server is busy')), \
                mock.patch.object(run.time, 'sleep') as sleep:
            client = DrainingClient()
            with self.assertRaisesRegex(RuntimeError, 'busy'):
                run.measure(client, {}, Path(directory) / 'case')
            sleep.assert_not_called()
            self.assertNotIn('/v1/chat/completions', client.routes)

    def test_usage_disagreement_excludes_interval(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, 'Invalid completion'):
                run.measure(FakeClient(completion_tokens=9), {}, Path(directory) / 'case')

    def test_generation_formula_excludes_first_token(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run.measure(FakeClient(), {}, Path(directory) / 'case')
        self.assertEqual(result['generation_tps'], 100)
        self.assertAlmostEqual(result['accepted_fraction'], 2 / 7)

    def test_incomplete_tool_is_not_successful_tool_task(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run.measure(FakeClient(), {'tools': [run.TOOL]}, Path(directory) / 'case')
        self.assertTrue(result['ok'])
        self.assertFalse(result['tool_call_complete'])
        self.assertFalse(result['tool_schema_valid'])


if __name__ == '__main__':
    unittest.main()
