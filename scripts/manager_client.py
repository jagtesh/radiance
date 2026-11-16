"""radiance manager, as the operator scripts reach it: radiance.conf (its [manager] listen and
api-keys-file), and requests with the key, which is never printed or put in an error.

    import manager_client
    manager_client.add_arguments(parser)          # --config, --manager, --api-key-file
    client = manager_client.from_args(args)
    client.get('/manager/status'); client.post('/v1/images/generations', {...})
    client.control('/manager/stop?model=krea2')   # loopback /manager/* needs no key
"""
import json
from pathlib import Path
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


class ManagerError(Exception):
    pass


def parse_ini(text):
    """radiance.conf by the manager's rules (manager/src/config.rs): section -> [(key, value)]. A
    comment starts a line with # or ; or follows whitespace; a repeated header appends."""
    sections, current = {}, None
    for raw in text.splitlines():
        line = raw
        for i, c in enumerate(line):
            if c in '#;' and (i == 0 or line[i - 1] in ' \t'):
                line = line[:i]
                break
        line = line.strip()
        if not line:
            continue
        if line.startswith('[') and line.endswith(']'):
            current = sections.setdefault(line[1:-1].strip(), [])
        elif current is not None and '=' in line:
            key, _, value = line.partition('=')
            current.append((key.strip(), value.strip()))
    return sections


class Conf:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.sections = parse_ini(self.path.read_text())

    def get(self, section, key, default=''):
        values = [v for k, v in self.sections.get(section, []) if k == key]
        return values[-1] if values else default

    def resolve(self, value):
        """A path option: relative to the settings file's directory, as the manager reads it."""
        p = Path(value)
        return p if p.is_absolute() else self.path.parent / p

    def models(self):
        return [s[len('model:'):] for s in self.sections if s.startswith('model:')]

    def manager_url(self):
        listen = self.get('manager', 'listen', '0.0.0.0:8000')
        host, _, port = listen.rpartition(':')
        host = '127.0.0.1' if host in ('', '0.0.0.0', '[::]', '::') else host.strip('[]')
        return f'http://{host}:{port}'

    def api_key(self, override=None):
        path = Path(override) if override else (self.resolve(self.get('manager', 'api-keys-file'))
                                                if self.get('manager', 'api-keys-file') else None)
        if path is None:
            return ''
        try:
            lines = [line.strip() for line in path.read_text().splitlines()]
        except OSError as error:
            raise ManagerError(f'cannot read the API key file {path}: {error.strerror}') from None
        key = next((line for line in lines if line and not line.startswith('#')), None)
        if key is None:
            raise ManagerError(f'no key in {path}')
        return key


class Client:
    def __init__(self, url, key):
        self.url = url.rstrip('/')
        self._key = key

    def __repr__(self):
        return f'Client({self.url!r})'

    def request(self, method, path, body=None, timeout=30, auth=True):
        headers = {}
        if auth and self._key:
            headers['Authorization'] = 'Bearer ' + self._key
        data = None
        if body is not None:
            headers['Content-Type'] = 'application/json'
            data = json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()
        except OSError as error:
            raise ManagerError(f'{method} {self.url}{path}: {error}') from None

    def get(self, path, timeout=30):
        status, body = self.request('GET', path, timeout=timeout)
        if status != 200:
            raise ManagerError(f'GET {self.url}{path}: HTTP {status}: {body[:200].decode(errors="replace")}')
        return json.loads(body)

    def post(self, path, body, timeout=1800):
        return self.request('POST', path, body, timeout=timeout)

    def control(self, path, timeout=120):
        """POST /manager/...: loopback only, no key."""
        return self.request('POST', path, timeout=timeout, auth=False)

    def worker(self, model):
        """`model`'s entry in /manager/status (state, pid, port, in_flight, ...), or None."""
        for w in self.get('/manager/status').get('workers', []):
            if w.get('model') == model:
                return w
        return None


def add_arguments(parser):
    parser.add_argument('--config', type=Path, default=ROOT / 'radiance.conf',
                        help='the settings file the manager runs with (default: radiance.conf)')
    parser.add_argument('--manager', help="the manager's URL (default: radiance.conf's [manager] listen on loopback)")
    parser.add_argument('--api-key-file', help="default: radiance.conf's [manager] api-keys-file")


def from_args(args):
    conf = Conf(args.config)
    return Client(args.manager or conf.manager_url(), conf.api_key(args.api_key_file))
