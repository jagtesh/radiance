import unittest
from profile_summary import summarize, category


class ProfileTests(unittest.TestCase):
    def test_uses_last_complete_snapshot_not_sum_or_partial_tail(self):
        def snapshot(ms):
            return (f'per-op timing, rank 0. Not comparable with an unprofiled run:\n'
                    f'  2 {ms:.3f} 100.00 dev - 3.00 gemm_nt M=8 N=16 #4 layer.weight\n'
                    f'  total {ms:.3f} (waited 0.006 ms besides)\n')
        result = summarize(snapshot(1) + snapshot(2) + 'per-op timing, rank 0.\n')
        rank = result['ranks'][0]
        self.assertEqual(rank['total_ms'], 2)
        self.assertEqual(rank['categories_ms'], {'target projections': 2})
        self.assertEqual(len(rank['rows']), 1)

    def test_forest_commit_is_separate_from_target_and_drafter(self):
        for op in ('forest_state_pack', 'forest_kv_pack', 'forest_rows_pack'):
            self.assertEqual(category({'op':op, 'weight':'-'}), 'selected path commit')
        self.assertEqual(category({'op':'gdn_tree_update', 'weight':'layer.weight'}),
                         'convolution and recurrent state')

    def test_missing_profile_is_not_zero_cost(self):
        with self.assertRaises(ValueError):
            summarize('server stopped\n')


if __name__ == '__main__':
    unittest.main()
