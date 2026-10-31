import json
from pathlib import Path
import tempfile
import unittest
from interval_summary import summarize


class IntervalTests(unittest.TestCase):
    def test_burst_alignment_does_not_drop_shorter_full_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'manifest.json').write_text(json.dumps({'prompts':[{'id':'x','category':'coding'}],
                'sampling':[{'name':'greedy'}],'repeats':1}))
            (root/'x-greedy-0.json').write_text(json.dumps({'ok':True,'early_stop':False,
                'intervals':[{'from_token':0,'to_token':513,'tps':100},
                             {'from_token':513,'to_token':1024,'tps':120},
                             {'from_token':1024,'to_token':1032,'tps':130,'partial':True}]}))
            result=summarize(root)
            self.assertEqual(len(result['intervals']),2)
            self.assertEqual(result['intervals'][1]['token_span_min'],511)
            self.assertTrue(result['intervals'][0]['includes_prefill'])
            self.assertFalse(result['intervals'][1]['includes_prefill'])
            self.assertEqual(result['excluded'][0]['reason'],'partial tail')


if __name__=='__main__':unittest.main()
