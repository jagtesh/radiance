"""CPU HTTP stand-in for native image router lifecycle tests; no inference."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import time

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
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        try:
            fields = json.loads(body) if 'json' in self.headers.get('Content-Type', '') else {}
        except ValueError:
            fields = {}
        # A test can hold a request open to fill the router's admission bound.
        time.sleep(min(float(fields.get('hold_seconds', 0)), 30))
        # The request as this process received it, after the router's filters.
        self.reply({'data': [{'b64_json': 'iVBORw0KGgo='}], 'received': fields, 'port': args.port})


ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
