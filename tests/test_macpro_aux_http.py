"""Host contract tests; no Mac/GPU execution claim."""
import asyncio
import importlib.util
import json
from pathlib import Path
import threading
import time
import unittest
from unittest.mock import patch
from contextlib import nullcontext
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location('qwen_aux_http', Path(__file__).parents[1] / 'deploy/macpro/qwen_aux_http.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Encoder:
    def __init__(self):
        self.weights = object()
        self.tokenizer = {'used': False}
        self.seen = []
        self.barrier = threading.Barrier(2)

    def encode_images(self, images):
        return images

    def encode(self, prompt, images, keep_vision):
        self.barrier.wait(timeout=10)
        self.tokenizer['used'] = True
        self.seen.append((id(self.weights), id(self.tokenizer)))
        return {}, {}


class Request:
    content_type = 'application/octet-stream'
    path = '/encode'
    def __init__(self, app):
        self.app = app

    async def read(self):
        return b'0123456789abcdef'


class Tests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_handlers_share_weights_and_isolate_tokenizer(self):
        encoder = Encoder()
        app = module.create_app(None, encoder, {},
            lambda metadata, tensors: json.dumps(metadata).encode(),
            lambda payload: ({'images': [], 'prompt': 'test', 'encode_negative': False,
                              'keep_vision': False}, {}),
            lambda images: ([], {}), lambda records, tensors: [])
        route = next(r for r in app.router.routes() if r.method == 'POST' and r.resource.canonical == '/encode')
        with patch.dict('sys.modules', {'torch': SimpleNamespace(inference_mode=nullcontext)}):
            replies = await asyncio.gather(route.handler(Request(app)), route.handler(Request(app)))
        self.assertEqual([r.status for r in replies], [200, 200])
        self.assertEqual(len(encoder.seen), 2)
        self.assertEqual(encoder.seen[0][0], encoder.seen[1][0])
        self.assertNotEqual(encoder.seen[0][1], encoder.seen[1][1])
        self.assertFalse(encoder.tokenizer['used'])
        await asyncio.sleep(0)
        self.assertFalse(app['inflight'])


if __name__ == '__main__':
    unittest.main()
