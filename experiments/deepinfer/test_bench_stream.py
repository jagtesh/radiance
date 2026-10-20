#!/usr/bin/env python3
"""HTTP-independent regressions for native SSE benchmark success/error accounting."""
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('stream_test_bench',Path(__file__).with_name('bench.py'))
bench=importlib.util.module_from_spec(spec); spec.loader.exec_module(bench)


def stream(*events):
    data=b''.join(b'data: '+json.dumps(e).encode()+b'\n\n' for e in events)
    return io.BytesIO(data+b'data: [DONE]\n\n')


def final(**overrides):
    value=dict(stop=True,stop_type='limit',timings=dict(prompt_n=8,prompt_ms=2,predicted_n=2,predicted_ms=4))
    value.update(overrides)
    return value


class NativeStreamTests(unittest.TestCase):
    def call(self,*events,n_predict=2):
        with patch.object(bench.urllib.request,'urlopen',return_value=stream(*events)) as mocked:
            result=bench.request('http://unused.invalid',dict(prompt='neutral',temperature=0,n_predict=n_predict),'mock',0)
        mocked.assert_called_once()
        return result

    def test_normal_stream_preserves_tokens_and_timings(self):
        result=self.call(dict(content='ab',tokens=[10,11]),final())
        self.assertTrue(result['ok'])
        self.assertEqual(result['tokens'],[10,11])
        self.assertEqual(result['timings']['predicted_n'],2)

    def test_actual_server_error_after_empty_stop_record_is_not_success(self):
        detail=dict(message='kernel dispatch unsupported shape M=8',type='server_error',code='device_error')
        result=self.call(dict(stop=True,stop_type='none'),dict(error=detail))
        self.assertFalse(result['ok'])
        self.assertEqual(result['sse_error'],detail)
        self.assertIn('unsupported shape',result['error'])

    def test_error_before_final_and_error_after_valid_final_both_fail(self):
        detail=dict(message='device fault')
        for events in ((dict(error=detail),),
                       (dict(tokens=[10,11],content='ab'),final(),dict(error=detail))):
            with self.subTest(events=events):
                self.assertFalse(self.call(*events)['ok'])

    def test_partial_tokens_do_not_hide_stream_error(self):
        result=self.call(dict(tokens=[10],content='a'),dict(error={'message':'failed'}))
        self.assertFalse(result['ok'])
        self.assertEqual(result['tokens'],[10])
        self.assertEqual(result['partial_output_text'],'a')

    def test_missing_timings_empty_tokens_and_invalid_stop_fail(self):
        for events in ((dict(tokens=[10]),final(timings={})),
                       (final(),),
                       (dict(tokens=[10]),final(stop_type='none')),
                       (dict(tokens=[10]),final(finish_reason='error')),
                       (dict(tokens=[10]),)):
            with self.subTest(events=events):
                self.assertFalse(self.call(*events)['ok'])

    def test_invalid_timing_values_fail(self):
        for key,value in [('predicted_n',0),('predicted_ms',-1),('prompt_ms',float('nan'))]:
            f=final(); f['timings'][key]=value
            with self.subTest(key=key,value=value):
                self.assertFalse(self.call(dict(tokens=[10,11]),f)['ok'])

    def test_early_eos_with_one_token_is_valid(self):
        f=final(stop_type='eos'); f['timings'].update(predicted_n=1,predicted_ms=0)
        self.assertTrue(self.call(dict(tokens=[10]),f,n_predict=16)['ok'])

    def test_intentional_zero_prediction_is_allowed(self):
        self.assertTrue(self.call(final(timings={}),n_predict=0)['ok'])


if __name__=='__main__': unittest.main()
