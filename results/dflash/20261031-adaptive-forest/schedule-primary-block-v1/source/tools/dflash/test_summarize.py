import json
from pathlib import Path
import tempfile
import unittest
from summarize import summarize


class AcceptanceTests(unittest.TestCase):
    def fixture(self, path, tokens=4096, failed=None):
        job=json.loads(Path(__file__).with_name('suite.json').read_text())
        (path/'manifest.json').write_text(json.dumps(job))
        for p in job['prompts']:
            for mode in job['sampling']:
                for repeat in range(5):
                    name=f"{p['id']}-{mode['name']}-{repeat}"
                    (path/(name+'.json')).write_text(json.dumps({
                        'ok': name != failed, 'generation_tps': 155,
                        'final': {'timings': {'predicted_n': tokens}},
                        'memory_after': {'mem_info_vram_total': 32*1024**3,
                                         'mem_info_vram_used': 25*1024**3}}))

    def test_throughput_does_not_imply_soak_or_quality(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);self.fixture(path)
            result=summarize(path)
            self.assertTrue(all(g['throughput_gate_passed'] for g in result['groups']))
            self.assertFalse(result['accepted'])

    def test_early_stops_are_not_sustained(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);self.fixture(path,tokens=128)
            result=summarize(path)
            self.assertTrue(all(g['early_stops']==15 for g in result['groups']))
            self.assertTrue(all(not g['throughput_gate_passed'] for g in result['groups']))

    def test_short_output_cap_is_not_a_natural_early_stop(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);self.fixture(path,tokens=512)
            job=json.loads((path/'manifest.json').read_text());job['output_tokens']=512
            (path/'manifest.json').write_text(json.dumps(job))
            result=summarize(path)
            self.assertTrue(all(g['short_caps']==15 for g in result['groups']))
            self.assertTrue(all(g['early_stops']==0 for g in result['groups']))
            self.assertTrue(all(g['sustained_samples']==0 for g in result['groups']))
            self.assertFalse(result['suite_contract_valid'])
            self.assertTrue(all(not g['throughput_gate_passed'] for g in result['groups']))

    def test_missing_and_failed_samples_are_retained(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);self.fixture(path,failed='code-cache-greedy-0')
            (path/'code-cache-greedy-1.json').unlink()
            g=summarize(path)['groups'][0]
            self.assertEqual((g['failures'],g['pending'],g['sustained_samples']),(1,1,13))
            self.assertFalse(g['throughput_gate_passed'])

    def test_wrong_suite_cannot_pass_even_with_fast_samples(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);self.fixture(path)
            job=json.loads((path/'manifest.json').read_text());job['prompt_tokens']=128
            (path/'manifest.json').write_text(json.dumps(job))
            result=summarize(path)
            self.assertFalse(result['suite_contract_valid'])
            self.assertTrue(all(not g['throughput_gate_passed'] for g in result['groups']))


if __name__=='__main__':
    unittest.main()
