#!/usr/bin/env python3
"""Pin and launch an isolated Radiance process; all inference requests use C++."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--profile', type=Path, default=Path(__file__).with_name('profiles')/'native-linear.json')
    ap.add_argument('--suite', type=Path, default=Path(__file__).with_name('suite.json'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--runner', type=Path, default=ROOT/'build/native-main/bin/rad-dflash-bench')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    lock = open('/tmp/radiance-gpu-experiments.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    profile = json.loads(args.profile.read_text())
    suite = json.loads(args.suite.read_text())
    from urllib.parse import urlparse
    endpoint = urlparse(suite['base_url'])
    assert endpoint.hostname == '127.0.0.1' and endpoint.scheme == 'http'
    probe = socket.socket()
    # Permit a completed run's TIME_WAIT sockets; a live listener still fails.
    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    probe.bind((endpoint.hostname, endpoint.port))
    probe.close()
    command = [s.replace('{root}', str(ROOT)) for s in profile['command']]
    for key, value in (('--host', '127.0.0.1'), ('--port', str(endpoint.port))):
        if key in command:
            command[command.index(key)+1] = value
        else:
            command.extend([key, value])
    assert int(command[command.index('--gpu-headroom-mib')+1]) >= 6144
    assert command[command.index('--critic-concurrency')+1] == '1'
    env = os.environ.copy()
    # Diagnostic overrides must not leak into uninstrumented throughput runs.
    for key in list(env):
        if key.startswith(('RADIANCE_EXP_', 'RADIANCE_DEBUG_', 'RADIANCE_AQL_TRACE_',
                           'RADIANCE_DFLASH_TRACE', 'RADIANCE_TRACE_ALLOC',
                           'RAD_TRACE', 'RAD_R4D_TRACE', 'MC_')):
            del env[key]
    env.update({k: v.replace('{root}', str(ROOT)) for k, v in profile.get('environment', {}).items()})
    home = Path(env['RADIANCE_HOME'])
    files = [Path(command[0]), Path(command[command.index('--model')+1]), args.profile, args.suite,
             args.runner, Path(__file__), Path(__file__).with_name('runner.cpp')]
    files.extend(p for p in home.rglob('*') if p.is_file())
    pins = {str(p.resolve()): digest(p) for p in files}
    receipt = {'command': command, 'profile': profile, 'sha256': pins, 'passed': False}
    (args.out/'launch.json').write_text(json.dumps(receipt, indent=2)+'\n')
    source_dir = args.out/'harness-source'
    source_dir.mkdir()
    for p in (Path(__file__), Path(__file__).with_name('runner.cpp'), args.profile, args.suite):
        shutil.copyfile(p, source_dir/p.name)
    print('Pinned artifacts; launching isolated server', flush=True)
    child = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    stop_monitor = threading.Event()
    def monitor():
        device = Path(suite['gpu_sysfs'])
        with (args.out/'vram.jsonl').open('w', buffering=1) as f:
            while not stop_monitor.is_set():
                try:
                    f.write(json.dumps({'monotonic_ns': time.monotonic_ns(),
                        'used_bytes': int((device/'mem_info_vram_used').read_text()),
                        'total_bytes': int((device/'mem_info_vram_total').read_text())})+'\n')
                except OSError as exc:
                    f.write(json.dumps({'error': str(exc)})+'\n')
                stop_monitor.wait(.1)
    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        with (args.out/'server.log').open('w') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            receipt['child_pid'] = child.pid
            deadline = time.monotonic()+300
            while time.monotonic()<deadline:
                if child.poll() is not None:
                    raise RuntimeError(f'server exited {child.returncode}; see server.log')
                try:
                    with urllib.request.urlopen(suite['base_url']+'/health', timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(.25)
            else:
                raise RuntimeError('server readiness timeout')
            with urllib.request.urlopen(suite['base_url']+'/server_info', timeout=10) as response:
                info = json.load(response)
            (args.out/'server-info.json').write_text(json.dumps(info, indent=2)+'\n')
            (args.out/'process-maps.txt').write_text(Path(f'/proc/{child.pid}/maps').read_text())
            assert info['server']['normal_concurrency'] == 1
            assert info['server']['critic']['concurrency'] == 1
            result = subprocess.run([str(args.runner), str(args.suite), str(args.out/'measurements')], cwd=ROOT)
            receipt['runner_returncode'] = result.returncode
            receipt['passed'] = result.returncode == 0
            if result.returncode:
                raise RuntimeError('benchmark failed; receipts preserved')
            if suite.get('coupling_postchecks', False):
                check = subprocess.run([sys.executable,
                    str(Path(__file__).with_name('coupling_postcheck.py')),
                    suite['base_url'], str(args.out/'postchecks.json')], cwd=ROOT)
                receipt['postcheck_returncode'] = check.returncode
                receipt['passed'] = check.returncode == 0
                if check.returncode:
                    raise RuntimeError('API postchecks failed; receipts preserved')
    finally:
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                receipt['forced_kill'] = True
        stop_monitor.set()
        watcher.join()
        receipt['child_returncode'] = None if child is None else child.returncode
        (args.out/'launch.json').write_text(json.dumps(receipt, indent=2)+'\n')


if __name__ == '__main__':
    main()
