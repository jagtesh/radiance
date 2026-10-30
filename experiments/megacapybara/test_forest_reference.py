import itertools
import math
import random
import unittest

from forest_reference import build_forest, verify


def target(prefix):
    return {0: 0.7, 1: 0.3} if prefix[-1] == 0 else {0: 0.2, 1: 0.8}


def proposal(depth, previous):
    return {0: 0.35, 1: 0.65} if previous == 0 else {0: 0.6, 1: 0.4}


class ForestTest(unittest.TestCase):
    def test_target_law(self):
        # Complete independent forests after a miss; compare three-token sequence law.
        for mode, policy in itertools.product(('agreement', 'coupled'), ('breadth', 'priority')):
            counts = {key: 0 for key in itertools.product((0, 1), repeat=3)}
            seeds = random.Random(819 + (mode == 'coupled'))
            trials = 12000
            for _ in range(trials):
                prefix = (0,)
                while len(prefix) < 4:
                    forest = build_forest(prefix, [[0, 1]] * 3, proposal, target,
                                          seed=seeds.getrandbits(128), depth=3, rows=8, width=2,
                                          policy=policy)
                    prefix += tuple(verify(forest, mode)['tokens'])
                counts[prefix[1:4]] += 1
            for seq, count in counts.items():
                prev, expected = 0, 1.0
                for token in seq:
                    expected *= target((prev,))[token]
                    prev = token
                # Six standard errors with a small finite-sample allowance.
                tolerance = 6 * math.sqrt(expected * (1 - expected) / trials) + 0.002
                self.assertLess(abs(count / trials - expected), tolerance, (mode, policy, seq, count))

    def test_budget_prefix_and_primary(self):
        seen = []
        def oracle(prefix):
            seen.append(prefix)
            return target(prefix)
        for rows in (8, 12, 16):
            for width in (2, 3):
                forest = build_forest((9, 0), [[0, 1]] * 7, proposal, oracle,
                                      seed=42, depth=7, rows=rows, width=width)
                self.assertLessEqual(len(forest.nodes), rows)
                self.assertEqual(forest.nodes[0].prefix, (9, 0))
                for node in forest.nodes:
                    self.assertIn(node.prefix, seen)
                    if node.parent is not None:
                        parent = forest.nodes[node.parent]
                        self.assertEqual(node.prefix[:-1], parent.prefix)
                        self.assertEqual(parent.children[node.prefix[-1]], node.index)
                    if node.q is not None:
                        self.assertIn(node.primary, node.children)
                out = verify(forest, 'coupled')
                self.assertLessEqual(out['verified_rows'], rows)
                self.assertLessEqual(len(out['tokens']), 8)
                for event in out['events']:
                    self.assertEqual(event['prefix'], forest.nodes[event['node']].prefix)

    def test_forest_recovers_more_than_single_path(self):
        # Same deterministic primary, exact two-token Q support is not required here: Q
        # nearly always picks 0 and the extra child covers the other target draw.
        def q(_depth, _previous): return {0: 0.999999, 1: 0.000001}
        def p(_prefix): return {0: 0.5, 1: 0.5}
        for mode in ('agreement', 'coupled'):
            forest_total = line_total = 0
            for seed in range(1000):
                forest = build_forest((0,), [[0, 1]] * 2, q, p, seed=seed, depth=2, rows=8, width=2)
                line = build_forest((0,), [[0, 1]] * 2, q, p, seed=seed, depth=2, rows=8, width=2)
                for node in line.nodes:
                    node.children = {t: i for t, i in node.children.items() if t == node.primary}
                forest_total += len(verify(forest, mode)['tokens'])
                line_total += len(verify(line, mode)['tokens'])
            self.assertGreater(forest_total, line_total, mode)

    def test_invalid_q(self):
        with self.assertRaises(ValueError):
            build_forest((0,), [[0, 1]], lambda *_: {}, target, seed=1, depth=1)
        with self.assertRaises(ValueError):
            build_forest((0,), [[0, 1]], lambda *_: {0: 1.0}, target, seed=1, depth=1)

    def test_width_three_and_single_use(self):
        def p(prefix): return {0: 0.1, 1: 0.3, 2: 0.6} if prefix[-1] == 0 else {0: 0.5, 1: 0.25, 2: 0.25}
        def q(_depth, _previous): return {0: 0.5, 1: 0.3, 2: 0.2}
        counts = {(a, b): 0 for a in range(3) for b in range(3)}
        for mode in ('agreement', 'coupled'):
            counts = dict.fromkeys(counts, 0)
            for seed in range(6000):
                forest = build_forest((0,), [[0, 1, 2]] * 2, q, p,
                                      seed=seed, depth=2, rows=16, width=3)
                self.assertEqual(len(forest.nodes[0].children), 3)
                result = verify(forest, mode)
                counts[tuple(result['tokens'][:2])] += 1
                if seed == 0:
                    with self.assertRaises(ValueError): verify(forest, mode)
            for (a, b), count in counts.items():
                expected = p((0,))[a] * p((a,))[b]
                self.assertLess(abs(count / 6000 - expected),
                                6 * math.sqrt(expected * (1 - expected) / 6000) + 0.002)

    def test_linear_spine_and_deterministic_agreement(self):
        for width in (1, 2):
            forest = build_forest((0,), [[0, 1]] * 7, proposal, target,
                                  seed=1, depth=7, rows=8, width=width,
                                  policy='spine', sample_primary=False)
            self.assertEqual(len(forest.nodes), 8)
            self.assertEqual(max(n.depth for n in forest.nodes), 7)
            self.assertEqual(forest.nodes[0].primary, 1)
            with self.assertRaises(ValueError): verify(forest, 'coupled')
            verify(forest, 'agreement')

    def test_priority_forks_root_before_tail(self):
        def q(depth, _prev): return {0: .51, 1: .49} if depth == 0 else {0: .99, 1: .01}
        args = ((0,), [[0, 1]] * 7, q, target)
        priority = build_forest(*args, seed=1, depth=7, rows=12, width=2,
                                sample_primary=False, policy='priority')
        tail = build_forest(*args, seed=1, depth=7, rows=12, width=2,
                            sample_primary=False, policy='spine')
        self.assertIn(1, priority.nodes[0].children)
        branch = priority.nodes[priority.nodes[0].children[1]]
        self.assertIn(0, branch.children)
        self.assertNotIn(1, tail.nodes[0].children)
        self.assertEqual(len(priority.nodes), 12)
        verify(priority, 'agreement')

    def test_eos_never_queries_terminal_prefix(self):
        def oracle(prefix):
            if prefix[-1] == 1:
                raise AssertionError('queried an EOS prefix')
            return {1: 1.0}
        def q(_depth, _previous): return {0: .2, 1: .8}
        for policy in ('priority', 'spine', 'breadth'):
            for mode in ('agreement', 'coupled'):
                forest = build_forest((0,), [[0, 1]] * 7, q, oracle, seed=3,
                                      depth=7, rows=12, width=2, policy=policy, eos_tokens={1})
                self.assertTrue(all(n.prefix[-1] != 1 for n in forest.nodes))
                result = verify(forest, mode)
                self.assertEqual(result['tokens'], [1])
                self.assertTrue(result['events'][-1]['eos'])


if __name__ == '__main__':
    unittest.main()
