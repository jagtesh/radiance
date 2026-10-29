"""Run over SSH: native Mac inference stays on the Mac, including its API key.

Only standard-library imports are needed in this bridge. The existing native
server owns tokenization, vision preprocessing and C++/Metal inference.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request


def emit(value):
    print(json.dumps(value), flush=True)


def main():
    config = json.loads(base64.b64decode(sys.argv[1]))
    root = Path(config['root'])
    settings = Path(config['settings'])
    # Read the native server's configured credential here; never send it over
    # the protocol, put it in arguments, or copy it to the generation host.
    key = json.loads(settings.read_text())['api_key']
    port = config['port']
    url = f'http://127.0.0.1:{port}'
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    process = None

    def request(path, body=None, timeout=180):
        req = urllib.request.Request(url + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        with opener.open(req, timeout=timeout) as response:
            data = response.read(2 * 1024 * 1024 + 1)
        if len(data) > 2 * 1024 * 1024:
            raise ValueError('Native response exceeds 2 MiB')
        return json.loads(data)

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    with tempfile.TemporaryDirectory(prefix='previewdiff-critic-') as temp:
        log_path = Path(temp) / 'server.log'
        try:
            if config.get('start_isolated', False):
                # Respect the native project's admission rule. Never stop a
                # resident worker or change launchd to make room for a probe.
                sys.path.insert(0, str(root))
                from scripts.native.gpu_admission import require_no_resident_worker
                require_no_resident_worker()
                with socket.socket() as probe:
                    if probe.connect_ex(('127.0.0.1', port)) == 0:
                        raise RuntimeError('Isolated critic port is already occupied')
                with log_path.open('wb') as log:
                    process = subprocess.Popen([
                        str(root / '.venv/bin/python'), '-m', 'scripts.native.serve',
                        '--package', str(root / config['package']),
                        '--binary', str(root / config['binary']),
                        '--host', '127.0.0.1', '--port', str(port),
                        '--cache-gib', '0.125', '--max-streams', '1',
                        '--max-active-tokens', '8192', '--mtplx-settings', str(settings),
                        '--worker-log', str(Path(temp) / 'worker.log')],
                        cwd=root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                deadline = time.monotonic() + 180
                while True:
                    if process.poll() is not None:
                        raise RuntimeError('Isolated native critic exited during startup')
                    try:
                        health = request('/health', timeout=2)
                        if health.get('vision_enabled'):
                            break
                    except (OSError, ValueError):
                        pass
                    if time.monotonic() > deadline:
                        raise TimeoutError('Isolated native critic startup timed out')
                    time.sleep(.25)
            else:
                health = request('/health')
            models = request('/v1/models')
            if config['model'] not in {m['id'] for m in models['data']}:
                raise ValueError('Configured critic is absent from the native model catalog')
            identity = None
            if config.get('start_isolated', False):
                manifest_path = root / config['package'] / 'manifest.json'
                manifest = json.loads(manifest_path.read_text())
                with (root / config['binary']).open('rb') as binary:
                    binary_sha = hashlib.file_digest(binary, 'sha256').hexdigest()
                identity = {'target_revision': manifest['target_revision'],
                    'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                    'native_binary_sha256': binary_sha,
                    'engine_revision': subprocess.check_output(
                        ['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()}
            emit({'ready': True, 'model': config['model'], 'health': health, 'identity': identity})
            for line in sys.stdin.buffer:
                try:
                    body = json.loads(line)
                    if body.get('close'):
                        break
                    if body.get('model') != config['model']:
                        raise ValueError('Unexpected critic model')
                    started = time.monotonic()
                    result = request('/v1/chat/completions', body)
                    emit({'response': result, 'elapsed_s': time.monotonic() - started})
                except Exception as error:
                    # Exception strings may contain HTTP detail; expose only
                    # the type. Native credentials never enter diagnostics.
                    emit({'error': type(error).__name__})
        except Exception as error:
            emit({'error': type(error).__name__, 'stage': 'startup'})
        finally:
            if process is not None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                # Reap any descendants left by a server startup failure.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


if __name__ == '__main__':
    main()
