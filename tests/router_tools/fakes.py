"""CPU stand-ins for radiance manager and its workers, for the operator tools' tests: no engine,
no GPU, loopback only."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading

ROOT = Path(os.environ.get('RADIANCE_TEST_ROOT') or Path(__file__).resolve().parents[2])
SECRET = 'tools-test-key-91c2'


class Server:
    """A ThreadingHTTPServer on a free loopback port whose routes are `handler(server, method, path,
    headers, body) -> (status, json)`; every request is recorded."""

    def __init__(self, handler):
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _do(self, method):
                n = int(self.headers.get('Content-Length') or 0)
                body = self.rfile.read(n) if n else b''
                outer.requests.append((method, self.path, dict(self.headers), body))
                status, value = handler(outer, method, self.path, self.headers, body)
                data = json.dumps(value).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._do('GET')

            def do_POST(self):
                self._do('POST')

        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), H)
        self.port = self.httpd.server_port
        self.url = f'http://127.0.0.1:{self.port}'
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def authorized(headers):
    return headers.get('Authorization') == f'Bearer {SECRET}'


def write_conf(folder, manager_port, extra_models=''):
    """A radiance.conf whose [manager] names the fake manager's port and a key file."""
    folder = Path(folder)
    (folder / 'keys').write_text(f'# keys\n{SECRET}\n')
    conf = folder / 'radiance.conf'
    conf.write_text(f'[model:radiance-swift]\nuse = text\n[model:krea2]\nuse = image\n{extra_models}'
                    f'[manager]\nlisten = 0.0.0.0:{manager_port}\napi-keys-file = keys\n')
    return conf
