import json
from pathlib import Path
import tempfile
import unittest

from quality_summary import summarize


class QualityGateTest(unittest.TestCase):
    def test_stale_assessment_and_capped_answer_cannot_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'measurements').mkdir()
            (root/'quality').mkdir()
            (root/'measurements/prompts.json').write_text(json.dumps([{'id': 'task'}]))
            for mode, stop in [('greedy', 'eos'), ('sampled', 'limit')]:
                name = 'task-'+mode+'-0.json'
                sample = {'ok': True, 'tokens': [1, 2], 'output_text': 'thinking</think>answer',
                          'output_sha256': 'current', 'final': {'stop_type': stop}}
                (root/'measurements'/name).write_text(json.dumps(sample))
                assessment = {'quality_passed': True,
                              'output_sha256': 'stale' if mode == 'greedy' else 'current'}
                (root/'quality'/name).write_text(json.dumps(assessment))
            result = summarize(root)
            self.assertFalse(result['quality_passed'])
            self.assertFalse(result['all_completed'])
            self.assertFalse(result['answers'][0]['assessment_matches_output'])
            self.assertFalse(result['answers'][1]['quality_passed'])

    def test_completed_reasoning_without_final_answer_stays_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'measurements').mkdir()
            (root/'measurements/prompts.json').write_text(json.dumps([{'id': 'task'}]))
            (root/'measurements/task-greedy-0.json').write_text(json.dumps({
                'ok': True, 'tokens': [1], 'output_text': 'still thinking',
                'final': {'stop_type': 'eos'}}))
            result = summarize(root)
            self.assertEqual([r['status'] for r in result['answers']], ['incomplete', 'pending'])
            self.assertFalse(result['quality_passed'])


if __name__ == '__main__':
    unittest.main()
