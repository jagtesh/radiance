import unittest

from first_rejection_report import report


def matched(step, seq, offset, coarse, retained, category):
    return (f'dflash_first_rejection step={step} generation=4 seq={seq} offset={offset} '
            f'n_spec=7 draft=42 target=43 coarse={coarse} retained={retained} category={category}\n')


class ReportTest(unittest.TestCase):
    def test_categories_offsets_and_unmatched(self):
        lines = ['ordinary log noise\n', matched(5, 10, 0, 0, 0, 'coarse_miss'),
                 matched(6, 10, 2, 1, 0, 'truncated'),
                 matched(7, 10, 6, 1, 1, 'selector_miss'),
                 'dflash_first_rejection_unmatched step=8 seq=10 offset=1\n']
        result = report(lines)
        self.assertTrue(result['valid'])
        self.assertEqual(result['categories'], {'coarse_miss': 1, 'truncated': 1, 'selector_miss': 1})
        self.assertEqual(result['offsets']['2']['truncated'], 1)
        self.assertEqual(result['capture_coverage']['matched_fraction'], 0.75)
        self.assertEqual(result['records'][0]['generation'], 4)
        self.assertFalse(result['records'][-1]['matched'])

    def test_malformed_and_contradictory(self):
        for line in ['dflash_first_rejection step=1 seq=2\n',
                     matched(1, 2, 0, 0, 1, 'selector_miss'),
                     matched(1, 2, 0, 1, 0, 'selector_miss'),
                     matched(1, 2, 7, 0, 0, 'coarse_miss')]:
            result = report([line])
            self.assertFalse(result['valid'])
            self.assertEqual(result['capture_coverage']['matched'], 0)

    def test_duplicate_excluded_even_when_unmatched(self):
        result = report([matched(1, 2, 0, 0, 0, 'coarse_miss'),
                         'dflash_first_rejection_unmatched step=1 seq=2 offset=0\n'])
        self.assertFalse(result['valid'])
        self.assertEqual(result['capture_coverage']['total_unique_rejections'], 0)
        self.assertEqual(result['errors'][0]['error'], 'duplicate step and seq')


if __name__ == '__main__':
    unittest.main()
