"""Check what the router discovers from a Radiance engine, through a private router and CPU-only
HTTP backends.

Upstream llama-swap recognises `owned_by: radiance` and reads the context length from the engine's
own /v1/models (`max_model_len`) when the model becomes ready, caching it in its store. The fork's
Radiance prober (tools, vision and token limits from /server_info) went with the patch on
2026-11-15; clients that need those read /upstream/<model>/server_info of a resident model."""
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

from support import ROOT, free_port


class RadianceMetadataTests(unittest.TestCase):
    def test_context_discovery_alias_routing_and_persistent_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            engines, models = [], {}
            try:
                for name, context, vision in [('swift', 8192, True), ('glimmer', 4096, False)]:
                    hits = Counter()
                    requests = []

                    def handler(model=name, ctx=context, images=vision, calls=hits, bodies=requests):
                        class Handler(BaseHTTPRequestHandler):
                            def log_message(self, *_):
                                pass

                            def reply(self, value):
                                encoded = json.dumps(value).encode()
                                self.send_response(200)
                                self.send_header('Content-Type', 'application/json')
                                self.send_header('Content-Length', str(len(encoded)))
                                self.end_headers()
                                self.wfile.write(encoded)

                            def do_GET(self):
                                calls[self.path] += 1
                                if self.path == '/v1/models':
                                    self.reply({'data': [{'id': model, 'owned_by': 'radiance',
                                                          'max_model_len': ctx}]})
                                elif self.path == '/server_info':
                                    self.reply({'server': {'max_model_len': ctx, 'max_num_seqs': 1,
                                                          'max_tokens_cap': None},
                                                'capabilities': {'chat': True, 'tools': True,
                                                                 'reasoning': True, 'grammar': True,
                                                                 'logprobs': True, 'image': images,
                                                                 'video': images, 'audio': False}})
                                elif self.path == '/props':
                                    self.reply({'chat_template_caps': {'supports_parallel_tool_calls': True}})
                                else:
                                    self.reply({'status': 'ok'})

                            def do_POST(self):
                                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                                bodies.append(body)
                                self.reply({'id': 'metadata-test', 'object': 'chat.completion', 'model': model,
                                            'choices': [{'index': 0, 'finish_reason': 'stop',
                                                         'message': {'role': 'assistant', 'content': 'OK'}}],
                                            'usage': {'prompt_tokens': 1, 'completion_tokens': 1,
                                                      'total_tokens': 2}})
                        return Handler

                    engine = ThreadingHTTPServer(('127.0.0.1', 0), handler())
                    thread = threading.Thread(target=engine.serve_forever, daemon=True)
                    thread.start()
                    engines.append((engine, thread, hits, requests))
                    models[name] = {
                        'cmd': shlex.join([sys.executable, '-c', 'import time; time.sleep(300)']),
                        'proxy': f'http://127.0.0.1:{engine.server_port}',
                        'useModelName': name, 'aliases': [name + '-alias'],
                        'checkEndpoint': '/health', 'ttl': 0,
                    }
                port = free_port()
                base = f'http://127.0.0.1:{port}'
                path = folder / 'config.json'
                path.write_text(json.dumps({'models': models, 'captureBuffer': 0,
                                            'store': {'path': str(folder / 'state.sqlite')}}))

                def api(route, body=None):
                    encoded = None if body is None else json.dumps(body).encode()
                    request = urllib.request.Request(base + route, data=encoded,
                                                     headers={'Content-Type': 'application/json'})
                    with urllib.request.urlopen(request, timeout=10) as response:
                        if route == '/health':
                            return response.status == 200
                        return json.load(response)

                def wait_for(predicate):
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        try:
                            value = predicate()
                            if value:
                                return value
                        except (OSError, urllib.error.URLError):
                            pass
                        time.sleep(.03)
                    self.fail('Private metadata router did not reach expected state')

                def cards():
                    return {m['id']: m for m in api('/v1/models')['data']}

                with (folder / 'router.log').open('wb') as log:
                    def start():
                        process = subprocess.Popen([str(ROOT / 'runtime/llama-swap/llama-swap'),
                                                    '-config', str(path), '-listen', f'127.0.0.1:{port}',
                                                    '-watch-config=false'], cwd=ROOT, stdout=log, stderr=log)
                        try:
                            wait_for(lambda: api('/health'))
                        except BaseException:
                            process.terminate()
                            process.wait(timeout=15)
                            raise
                        return process

                    process = start()
                    try:
                        for name, ctx, vision in [('swift', 8192, True), ('glimmer', 4096, False)]:
                            body = {'model': name + '-alias', 'messages': [{'role': 'user', 'content': 'hello'}],
                                    'max_tokens': 17, 'temperature': .25}
                            api('/v1/chat/completions', body)
                            wait_for(lambda: cards()[name].get('context_length'))
                            self.assertEqual(cards()[name]['context_length'], ctx)
                            received = engines[0 if name == 'swift' else 1][3][-1]
                            self.assertEqual(received, {**body, 'model': name})
                    finally:
                        process.terminate()
                        process.wait(timeout=15)
                    before = [dict(engine[2]) for engine in engines]
                    # Restart only this private CPU test router to prove cache durability.
                    process = start()
                    try:
                        restored = cards()
                        self.assertEqual(restored['swift']['context_length'], 8192)
                        self.assertEqual(restored['glimmer']['context_length'], 4096)
                        self.assertEqual(api('/running')['running'], [])
                        self.assertEqual([dict(engine[2]) for engine in engines], before)
                    finally:
                        process.terminate()
                        process.wait(timeout=15)
            finally:
                for engine, thread, _, _ in engines:
                    engine.shutdown()
                    engine.server_close()
                    thread.join(timeout=5)
