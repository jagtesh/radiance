#!/usr/bin/env python3
"""Validate native trace build isolation on an idle GPU; restore active services."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import bench

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--off-test', type=Path, required=True)
p.add_argument('--on-test', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
out = a.out.resolve()
if out.exists(): raise RuntimeError('Choose a new output directory to preserve prior evidence')
out.mkdir(parents=True)
states = {s: bench.state(s) for s in bench.SERVICES}
bench.save(out/'host-before.json', bench.metadata())
if bench.http('http://127.0.0.1:8000', '/health').get('in_flight'): raise RuntimeError('Radiance is busy')
q = bench.http('http://127.0.0.1:8188', '/queue')
if q.get('queue_running') or q.get('queue_pending'): raise RuntimeError('ComfyUI is busy')
results = []
try:
    subprocess.run(['systemctl', 'stop', *bench.SERVICES], check=True)
    time.sleep(5)
    for label, executable, cap in [('disabled', a.off_test, 128), ('enabled', a.on_test, 128), ('overflow', a.on_test, 1)]:
        executable = executable.resolve()
        path = out/(label+'.json')
        env = bench.runtime_env()
        env.update(RADIANCE_AQL_TRACE_PATH=str(path), RADIANCE_AQL_TRACE_CAP=str(cap))
        run = subprocess.run([str(executable)], env=env, capture_output=True, text=True, timeout=180)
        (out/(label+'.log')).write_text(run.stdout+run.stderr)
        item = {'test': label, 'returncode': run.returncode, 'binary': str(executable),
                'binary_sha256': hashlib.sha256(executable.read_bytes()).hexdigest(), 'trace_created': path.exists()}
        bench.save(out/(label+'-invocation.json'), item)
        assert run.returncode == 0, item
        if label == 'disabled':
            assert not path.exists(), 'Disabled build honored a trace environment variable'
        else:
            subprocess.run(['python3', str(Path(__file__).with_name('summarize-completion-trace.py')),
                            str(path), '--output', str(out/(label+'-summary.json'))], check=True)
            summary = json.loads((out/(label+'-summary.json')).read_text())
            raw = json.loads(path.read_text())
            assert summary['fixture_coverage_valid'] if label == 'enabled' else (not summary['source_valid'] and raw['dropped'] > 0)
        results.append(item)
    bench.save(out/'validation.json', {'all_passed': True, 'tests': results})
finally:
    for name in reversed(bench.SERVICES):
        if states[name] == 'active': subprocess.run(['systemctl', 'start', name], check=False)
    for _ in range(120):
        try: bench.http('http://127.0.0.1:8000', '/health'); break
        except Exception: time.sleep(1)
    bench.save(out/'host-after.json', bench.metadata())
