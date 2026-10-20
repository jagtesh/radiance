"""Offline schema/mapping regressions; no GPU or HTTP requests."""
import json
from pathlib import Path
import tempfile
import unittest

import ordered_native_report as report


class OrderedNativeReportTest(unittest.TestCase):
    def test_original_rank_mapping(self):
        self.assertEqual(report.SOURCES, {
            '05': 'native_norm_gather.cpp', '01': 'native_mxfp4_projection.cpp',
            '03': 'native_bf16_side.cpp', '04': 'native_gdn_state.cpp',
            '02': 'native_fp8_head.cpp'})

    def check_rows(self, fixture, rows, comparisons):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'invocation.json').write_text(json.dumps(dict(ok=True, returncode=0)))
            (root / 'measurements.jsonl').write_text('\n'.join(map(json.dumps, rows)))
            result = report.analyze(root, fixture)
            self.assertTrue(result['valid'], result['errors'])
            self.assertEqual(result['validated_comparisons'], comparisons)
            for other in {'02', '03', '04'} - {fixture}:
                self.assertFalse(report.analyze(root, other)['valid'])
            rows[:] = [r for r in rows if r['kind'] != 'correctness']
            (root / 'measurements.jsonl').write_text('\n'.join(map(json.dumps, rows)))
            self.assertFalse(report.analyze(root, fixture)['valid'])

    def test_03_is_bf16_side_48_layers(self):
        rows = [dict(kind='metadata', layers=48, N=96, K=5120)]
        rows += [dict(kind='correctness', M=m, layers=48, patterns=3,
                      bf16_byte_mismatches=0, input_output_canaries=True)
                 for m in list(range(1, 10)) + [16]]
        rows += [dict(kind='native_bf16_side_timing', M=m, mode=mode, us_per_layer=1)
                 for m in range(1, 9) for mode in ('baseline', 'specialized')]
        self.check_rows('03', rows, 1440)

    def test_04_is_gdn_state(self):
        rows = [dict(kind='metadata', layers=48, tokens=8, state_fp32=True,
                     state_slots_per_layer=2),
                dict(kind='correctness', layers=48, accepted_offsets=8, modes=3,
                     full_state_factors_convstate_bf16_fp8_scales_byte_mismatches=0,
                     canaries=True)]
        rows += [dict(kind='native_gdn_state_timing', store_nt=m, us_per_layer=1)
                 for m in range(3)]
        self.check_rows('04', rows, 768)

    def test_02_is_fp8_head(self):
        rows = [dict(kind='metadata', N=248320, K=5120,
                     scale_encoding='FP8_block128x128_BF16', aligned_variant=True)]
        rows += [dict(kind='correctness', M=m, patterns=3, N_cases=3,
                      candidate_modes=3, full_F32_byte_parity_and_guards=True)
                 for m in range(1, 9)]
        rows += [dict(kind='timing', M=m, mode=mode, us_per_head=1)
                 for m in range(1, 9)
                 for mode in ('baseline', 'scale_lds', 'aligned', 'aligned_scale_lds')]
        self.check_rows('02', rows, 216)


if __name__ == '__main__':
    unittest.main()
