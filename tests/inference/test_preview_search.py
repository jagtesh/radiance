"""CPU contracts for the experimental critic/search, not image-quality claims."""
import json
from pathlib import Path
import tempfile
import unittest

from experiments.previewdiff.critic import CriticError, parse_review
from experiments.previewdiff.search import run_search


def assessment(verdict='acceptable', score=90):
    return {'verdict': verdict, 'score': score,
        'issues': ['Fused fingers at image left'] if verdict == 'defective' else [],
        'correction': 'The left hand has five separate fingers.' if verdict == 'defective' else ''}


class Backend:
    identity = {'workflow': 'fake deterministic sampler'}

    def __init__(self):
        self.calls = []

    def prefix(self, *args):
        self.calls.append(('prefix', args))
        return 'NOISY', 'CLEAN'

    def resume(self, *args):
        self.calls.append(('resume', args))
        return 'control'

    def renoise(self, *args):
        self.calls.append(('renoise', args))
        return 'feedback'

    def decode(self, latent):
        return latent.encode()


class Critic:
    ready = {'ready': True, 'model': 'fake'}

    def __init__(self, *reviews):
        self.reviews = iter(reviews)
        self.calls = []

    def review(self, image, prompt, *, stage):
        self.calls.append((image, prompt, stage))
        value = next(self.reviews)
        if isinstance(value, Exception):
            raise value
        return {'assessment': value, 'raw': {'test': True}, 'elapsed_s': .01}


class ReviewTests(unittest.TestCase):
    def test_valid_and_fenced_reviews(self):
        for verdict in ('acceptable', 'defective', 'uncertain'):
            value = assessment(verdict)
            self.assertEqual(parse_review(json.dumps(value)), value)
            self.assertEqual(parse_review('```json\n' + json.dumps(value) + '\n```'), value)

    def test_missing_or_conflicting_fields_are_not_a_pass(self):
        valid = assessment()
        values = [None, 'not json', '{}', '[]', json.dumps({**valid, 'score': True}),
            json.dumps({**valid, 'score': 101}), json.dumps({**valid, 'score': float('nan')}),
            json.dumps({**valid, 'correction': 'change it'}),
            json.dumps({**valid, 'issues': ['none']}),
            json.dumps({**valid, 'verdict': 'defective'}),
            json.dumps({**valid, 'extra': 'ignored?'}),
            json.dumps({**valid, 'verdict': ['acceptable']})]
        for value in values:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_review(value)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.output = Path(self.temp.name) / 'new-run'
        self.backend = Backend()

    def tearDown(self):
        self.temp.cleanup()

    def run_search(self, critic, **extra):
        return run_search(self.backend, critic, prompt='portrait', seed=42, steps=8,
                          checkpoint=4, output=self.output, **extra)

    def test_defect_branches_from_clean_estimate_and_keeps_control(self):
        critic = Critic(assessment('defective'), assessment('defective', 55), assessment())
        result = self.run_search(critic)
        self.assertEqual([c[0] for c in self.backend.calls], ['prefix', 'resume', 'renoise'])
        self.assertEqual(self.backend.calls[1][1], ('NOISY', 'portrait', 42, 8, 4))
        branch = self.backend.calls[2][1]
        self.assertEqual((branch[0], *branch[2:]), ('CLEAN', 43, 8, 3))
        self.assertIn('five separate fingers', branch[1])
        self.assertTrue(all(call[1] == 'portrait' for call in critic.calls))
        self.assertEqual(result['selected'], 'feedback.png')
        self.assertTrue(result['accepted'])
        self.assertEqual(result['denoiser_steps'], 13)
        self.assertEqual({p.name for p in self.output.glob('*.png')},
                         {'preview.png', 'control.png', 'feedback.png'})
        self.assertEqual(json.loads((self.output / 'result.json').read_text()), result)

    def test_acceptable_control_wins_over_high_scoring_defective_branch(self):
        result = self.run_search(Critic(assessment('defective'), assessment('acceptable', 70),
                                       assessment('defective', 99)))
        self.assertEqual(result['selected'], 'control.png')

    def test_uncertain_preview_does_not_change_scene_or_retry(self):
        result = self.run_search(Critic(assessment('uncertain'), assessment('uncertain')))
        self.assertEqual(len(self.backend.calls), 2)
        self.assertFalse(result['accepted'])
        self.assertTrue(result['needs_review'])
        self.assertEqual(result['denoiser_steps'], 8)

    def test_bad_preview_review_preserves_evidence_and_finishes_control(self):
        result = self.run_search(Critic(CriticError('malformed', raw={'bad': 'reply'}), assessment()))
        self.assertEqual(len(self.backend.calls), 2)
        self.assertEqual(result['preview']['raw'], {'bad': 'reply'})
        self.assertTrue(result['accepted'])

    def test_failed_final_review_cannot_become_accepted(self):
        result = self.run_search(Critic(assessment(), CriticError('timeout')))
        self.assertFalse(result['accepted'])
        self.assertTrue(result['needs_review'])
        self.assertEqual(result['selected'], 'control.png')

    def test_failed_branch_keeps_control_and_failed_receipt(self):
        def fail(*args):
            raise RuntimeError('generation failed')
        self.backend.renoise = fail
        with self.assertRaises(RuntimeError):
            self.run_search(Critic(assessment('defective'), assessment()))
        receipt = json.loads((self.output / 'result.json').read_text())
        self.assertEqual(receipt['status'], 'failed')
        self.assertEqual(len(receipt['candidates']), 1)
        self.assertTrue((self.output / 'control.png').exists())

    def test_seed_wrap_is_explicit_and_bounded(self):
        result = run_search(self.backend,
            Critic(assessment('defective'), assessment(), assessment()), prompt='portrait',
            seed=2**53-1, steps=8, checkpoint=1, output=self.output)
        self.assertEqual(result['candidates'][1]['seed'], 0)
        self.assertEqual(result['candidates'][1]['start_step'], 0)

    def test_invalid_bounds_do_not_touch_backend_or_disk(self):
        for extra in ({'seed': -1}, {'seed': True}, {'steps': 101},
                      {'checkpoint': 0}, {'checkpoint': 8}, {'prompt': ' '}):
            args = dict(prompt='portrait', seed=42, steps=8, checkpoint=4, output=self.output)
            args.update(extra)
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                run_search(self.backend, Critic(), **args)
        self.assertEqual(self.backend.calls, [])
        self.assertFalse(self.output.exists())

    def test_existing_receipts_cannot_be_overwritten(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_search(Critic())
        self.assertEqual(self.backend.calls, [])
