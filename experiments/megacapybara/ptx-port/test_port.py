import unittest
from pathlib import Path

from driver_probe import fixture, reference
from isolate import isolate, SYMBOL, WALK_SYMBOL
from walk_probe import law, uniform


class PortTests(unittest.TestCase):
    def test_isolation_preserves_entry_and_header(self):
        path = Path(__file__).resolve().parents[1]/'recovered-v1.38/ptx-010.ptx'
        text = path.read_text()
        for symbol in [SYMBOL,WALK_SYMBOL]:
            result = isolate(text,symbol)
            self.assertEqual(result.splitlines()[:3],text.splitlines()[:3])
            self.assertEqual(result.count('.entry '),1)
            self.assertIn(symbol,result)
            self.assertTrue(result.endswith('}\n'))
            self.assertIn(result.split('\n',3)[3].rstrip(),text)

    def test_unknown_entry_rejected(self):
        with self.assertRaises(ValueError): isolate('.version 9.0','missing')

    def test_fixture_candidates_unique_and_bounded(self):
        buffers = fixture(3,2,'dyadic')
        for i in range(21):
            row = buffers[1][i*16:i*16+16]
            self.assertEqual(len(set(row)),16)
            self.assertTrue(all(0 <= token < 257 for token in row))
        self.assertEqual(buffers[1][0],0)
        self.assertEqual(buffers[1][-1],256)

    def test_flat_greedy_keeps_first_tie(self):
        picked,q = law([0.0]*16,0,1,0,1)
        self.assertEqual(picked,0)
        self.assertEqual(q,[1.0]+[0.0]*15)

    def test_flat_nucleus_keeps_first_half(self):
        picked,q = law([0.0]*16,1,0.5,42,1)
        self.assertLess(picked,8)
        self.assertEqual(q,[0.125]*8+[0.0]*8)

    def test_flat_nucleus_minimum_one(self):
        picked,q = law([0.0]*16,1,0.01,42,1)
        self.assertEqual(picked,0)
        self.assertEqual(q,[1.0]+[0.0]*15)

    def test_rng_bounds_and_coordinates(self):
        values = [uniform(s,r) for s in range(64) for r in range(1,8)]
        self.assertTrue(all(0 <= u < 1 for u in values))
        self.assertEqual(len(set(values)),len(values))

    def test_zero_pair_oracle_writes_only_valid_rows(self):
        buffers = fixture(1,0,'zero')
        result = reference(buffers,exact=True)
        self.assertEqual(result[16:256],buffers[-1][16:256])
        self.assertEqual(result[:16].tolist(),[0.0]*16)
        self.assertEqual(result[256:].tolist(),[0.0]*1536)


if __name__ == '__main__': unittest.main()
