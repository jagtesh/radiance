#!/usr/bin/env python3
"""Save command, environment overrides, exit status, elapsed time and both logs."""
import argparse
import hashlib
import json
import os
import signal
from pathlib import Path
import subprocess
import time

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--out', required=True, type=Path)
ap.add_argument('--timeout', type=int, default=180)
ap.add_argument('--env', action='append', default=[])
ap.add_argument('command', nargs=argparse.REMAINDER)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=False)
env = dict(os.environ)
overrides = dict(pair.split('=', 1) for pair in a.env)
env.update(overrides)
command = a.command[1:] if a.command[:1] == ['--'] else a.command
start = time.monotonic()
report = {'command': command, 'cwd': os.getcwd(), 'environment_overrides': overrides,
          'timeout_s': a.timeout}
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
report['experiment_sources_sha256'] = {
    str(path):digest(path) for path in sorted(Path(__file__).resolve().parent.iterdir())
    if path.is_file() and path.suffix in ('.py','.cpp','.hip','.hpp')}
report['command_input_sha256'] = {part:digest(Path(part)) for part in command
                                 if Path(part).is_file()}
with (a.out/'stdout.log').open('w') as stdout, (a.out/'stderr.log').open('w') as stderr:
    try:
        p = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr,start_new_session=True)
        p.wait(timeout=a.timeout)
        report['returncode'] = p.returncode
    except OSError as error:
        report['error'] = repr(error)
        report['returncode'] = 127
    except subprocess.TimeoutExpired:
        report['timed_out'] = True
        os.killpg(p.pid,signal.SIGTERM)
        try: p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait()
        report['returncode'] = p.returncode
report['elapsed_s'] = time.monotonic()-start
(a.out/'command.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report))
for name in ['stdout.log', 'stderr.log']:
    text = (a.out/name).read_text(errors='replace')
    print(name + ':\n' + text[-10000:])
raise SystemExit(124 if report.get('timed_out') else (report['returncode'] if report['returncode'] >= 0 else 128-report['returncode']))
