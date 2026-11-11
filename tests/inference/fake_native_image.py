"""CPU HTTP stand-in for native image router lifecycle tests; no inference."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os

parser = argparse.ArgumentParser()
parser.add_argument('--port', required=True, type=int)
parser.add_argument('--expect-env', help='NAME=value that the launch must have supplied')
args = parser.parse_args()
if args.expect_env:
    name, _, value = args.expect_env.partition('=')
    if os.environ.get(name) != value:
        raise SystemExit(f'{name} was not passed to the engine')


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
        self.reply({'data': []} if self.path == '/v1/models' else {'status': 'ready'})

    def do_POST(self):
        self.rfile.read(int(self.headers.get('Content-Length', 0)))
        self.reply({'data': [{'b64_json': 'iVBORw0KGgo='}]})


ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
