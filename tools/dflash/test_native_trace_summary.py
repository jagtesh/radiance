import unittest
from native_trace_summary import summarize


class NativeTraceTest(unittest.TestCase):
    def test_overlapping_queues_do_not_double_count_coverage(self):
        trace = {'valid': True, 'gpu_ticks_per_second': 1000, 'dispatches': []}
        for a, b in [(10, 20), (15, 25), (30, 32)]:
            trace['dispatches'].append({'kernel': 'matrix', 'phase': 'verify',
                'start_tick': a, 'end_tick': b, 'complete': True,
                'timestamp_valid': True, 'replay': True})
        result = summarize(trace)
        self.assertEqual(result['kernels'][0]['gpu_ms'], 22)
        self.assertEqual(result['recorded_kernel_union_ms'], 17)
        self.assertEqual(result['span_not_covered_by_recorded_kernels_ms'], 5)

    def test_invalid_trace_refuses_attribution(self):
        with self.assertRaises(ValueError):
            summarize({'valid': False, 'dropped': 1})


if __name__ == '__main__':
    unittest.main()
