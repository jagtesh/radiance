import math
from pathlib import Path
import tempfile
import unittest

from forest_reference import verify
from forest_shadow import Oracle, build_shadow, loopback_url, target_distribution, validate_capture


def response():
    alts = [{'id': i, 'logprob': -float(i)} for i in range(20)]
    return {'tokens': [0], 'completion_probabilities': [{'id': 0, 'top_logprobs': alts}]}


def capture(temperature=1):
    rows = [list(range(16)) for _ in range(7)]
    scores = [[[float(-i) for i in range(16)] for _ in range(1 if d == 0 else 16)]
              for d in range(7)]
    return validate_capture({'format': 'radiance-dflash-forest-1', 'prefix': [99, 0], 'anchor': 0,
                             'candidate_rows': rows, 'scores': scores,
                             'sampler': {'temperature': temperature, 'top_k': 20, 'top_p': .95},
                             'seq': 1, 'step': 2})


class ShadowTest(unittest.TestCase):
    def test_capture_accepts_roundtripped_float32_top_p_without_changing_it(self):
        c = capture()
        c['sampler']['top_p'] = 0.949999988079071
        self.assertEqual(validate_capture(c)['sampler']['top_p'], 0.949999988079071)
        c['sampler']['top_p'] = 0.94
        with self.assertRaises(ValueError): validate_capture(c)

    def test_reconstruction(self):
        self.assertEqual(target_distribution(response(), 0), {0: 1.0})
        p = target_distribution(response(), 1, .95)
        self.assertEqual(set(p), {0, 1, 2})
        self.assertAlmostEqual(sum(p.values()), 1)
        self.assertAlmostEqual(p[1] / p[0], math.exp(-1))
        bad = response(); bad['completion_probabilities'][0]['top_logprobs'][1]['id'] = 0
        with self.assertRaises(ValueError): target_distribution(bad, 1)
        bad = response(); bad['completion_probabilities'][0]['top_logprobs'].pop()
        with self.assertRaises(ValueError): target_distribution(bad, 1)
        bad = response(); bad['tokens'] = [4]
        with self.assertRaises(ValueError): target_distribution(bad, 0)

    def test_fake_cache_and_budget(self):
        sent = []
        with tempfile.TemporaryDirectory() as tmp:
            oracle = Oracle('http://127.0.0.1:18518', tmp, 2,
                            lambda body: sent.append(body) or response())
            self.assertEqual(oracle((99, 0), 0, .95), {0: 1.0})
            oracle((99, 0), 1, .95)
            self.assertEqual(oracle.calls, 1)
            self.assertEqual(len(sent), 1)
            self.assertTrue((Path(tmp) / 'oracle-0000-request.json').exists())
            self.assertTrue((Path(tmp) / 'oracle-0000-response.json').exists())
            oracle((99, 1), 1, .95)
            with self.assertRaises(RuntimeError): oracle((99, 2), 1, .95)
            self.assertEqual(oracle.calls, 2)

    def test_linear_and_forest_prefixes(self):
        seen = []
        def oracle(prefix, temp, top_p):
            seen.append(prefix)
            return {0: .5, 1: .5} if temp else {0: 1.0}
        for temperature in (0, 1):
            c = capture(temperature)
            for width, rows in ((1, 8), (2, 8), (2, 12), (2, 16), (3, 12), (3, 16)):
                forest = build_shadow(c, oracle, seed=42, rows=rows, width=width)
                self.assertLessEqual(len(forest.nodes), rows)
                if width == 1:
                    self.assertEqual(len(forest.nodes), 8)
                    self.assertEqual(forest.nodes[-1].depth, 7)
                for node in forest.nodes:
                    self.assertIn(node.prefix, seen)
                    if node.parent is not None:
                        self.assertEqual(node.prefix[:-1], forest.nodes[node.parent].prefix)
                self.assertLessEqual(len(verify(forest, 'coupled')['tokens']), 8)

    def test_agreement_argmax_and_spine(self):
        def oracle(prefix, temp, top_p): return {0: .5, 1: .5}
        forest = build_shadow(capture(), oracle, seed=2, rows=8, width=2, sample_primary=False)
        self.assertEqual(forest.nodes[0].primary, 0)
        self.assertEqual(max(node.depth for node in forest.nodes), 7)
        with self.assertRaises(ValueError): verify(forest, 'coupled')
        verify(forest, 'agreement')

    def test_priority_prefers_early_uncertainty(self):
        c = capture()
        c['scores'][0][0][0:2] = [math.log(.51), math.log(.49)]
        for depth in range(1, 7):
            for row in c['scores'][depth]:
                row[:] = [0.0, -5.0] + [-50.0] * 14
        def oracle(prefix, temp, top_p): return {0: .5, 1: .5}
        priority = build_shadow(c, oracle, seed=1, rows=12, width=2, sample_primary=False, policy='priority')
        tail = build_shadow(c, oracle, seed=1, rows=12, width=2, sample_primary=False, policy='spine')
        self.assertIn(1, priority.nodes[0].children)
        branch = priority.nodes[priority.nodes[0].children[1]]
        self.assertIn(0, branch.children)
        self.assertNotIn(1, tail.nodes[0].children)

    def test_eos_never_queries_terminal_prefix(self):
        def oracle(prefix, temp, top_p):
            if prefix[-1] == 1:
                raise AssertionError('queried an EOS prefix')
            return {1: 1.0}
        c = capture()
        for policy in ('priority', 'spine', 'breadth'):
            for mode in ('agreement', 'coupled'):
                forest = build_shadow(c, oracle, seed=3, rows=12, width=2, policy=policy,
                                      sample_primary=(mode == 'coupled'), eos_tokens={1})
                self.assertTrue(all(n.prefix[-1] != 1 for n in forest.nodes))
                result = verify(forest, mode)
                self.assertEqual(result['tokens'], [1])
                self.assertTrue(result['events'][-1]['eos'])

    def test_loopback_only(self):
        for url in ('https://localhost', 'http://example.org', 'http://127.0.0.1/extra',
                    'http://127.0.0.1@evil.test'):
            with self.assertRaises(ValueError): loopback_url(url)
        self.assertEqual(loopback_url('http://[::1]:18518/'), 'http://[::1]:18518')


if __name__ == '__main__':
    unittest.main()
