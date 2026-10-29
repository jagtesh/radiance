"""Fail closed without an already resident reserved lane; never launch a model."""
import json
import os
import unittest
from unittest.mock import patch

from experiments.previewdiff.critic import CriticError
from experiments.previewdiff.radiance_critic import RadianceCritic


class FakeCritic(RadianceCritic):
    def __init__(self,running=True,enabled=True,finish='stop'):
        with patch.dict(os.environ,CRITIC_TEST_KEY='test'):
            super().__init__(dict(base_url='http://127.0.0.1:8000',api_key_env='CRITIC_TEST_KEY',
                model='radiance-swift-critic-2k',backend_model='radiance-swift'))
        self.calls=[]
        self.running,self.enabled,self.finish=running,enabled,finish

    def request(self,path,body=None):
        self.calls.append((path,body))
        if path=='/running':
            return dict(running=[dict(model='radiance-swift',state='ready')] if self.running else [])
        if path.endswith('/server_info'):
            return dict(server=dict(normal_concurrency=1,critic=dict(concurrency=int(self.enabled))))
        return dict(choices=[dict(finish_reason=self.finish,message=dict(content=json.dumps(
            dict(verdict='uncertain',score=50,issues=['Details are unclear'],correction=''))))])


class RadianceCriticTests(unittest.TestCase):
    def test_unloaded_backend_is_not_started(self):
        critic=FakeCritic(running=False)
        with self.assertRaises(CriticError): critic.__enter__()
        self.assertEqual(critic.calls,[('/running',None)])

    def test_old_backend_is_not_sent_an_ineffective_cache_flag(self):
        critic=FakeCritic(enabled=False)
        with self.assertRaises(CriticError): critic.__enter__()
        self.assertTrue(all(body is None for path,body in critic.calls))

    def test_private_route_and_stop_keep_resident_model_owned_by_server(self):
        with FakeCritic() as critic:
            result=critic.review(b'\x89PNG\r\n\x1a\nfixture','hands',stage='final')
        path,body=critic.calls[-1]
        self.assertEqual(path,'/upstream/radiance-swift-critic-2k/internal/critic/chat/completions')
        self.assertEqual(body['model'],'radiance-swift')
        self.assertEqual(body['max_tokens'],128)
        self.assertFalse(body['cache_prompt'])
        self.assertEqual(result['assessment']['verdict'],'uncertain')
        self.assertFalse(any('unload' in path for path,body in critic.calls))

    def test_truncated_json_is_an_error_without_retry(self):
        with FakeCritic(finish='length') as critic:
            with self.assertRaises(CriticError):
                critic.review(b'\x89PNG\r\n\x1a\nfixture','hands',stage='preview')
        self.assertEqual(sum(body is not None for path,body in critic.calls),1)


if __name__=='__main__': unittest.main()
