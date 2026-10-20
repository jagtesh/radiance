#!/usr/bin/env python3
"""C1/11 GiB snapshot A/B while the existing ComfyUI workflow actually runs.

Opt-in runner. No deployment changes; restores original service states after work drains.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

bench = load('shared_candidate_bench', 'bench.py')
shared = load('shared_candidate_helpers', 'shared_suite.py')
COMFY = 'http://127.0.0.1:8188'
PRODUCTION = 'http://127.0.0.1:8000'
CANDIDATE = 'http://127.0.0.1:18080'

def queue_idle():
    queue = bench.http(COMFY, '/queue')
    return not (queue.get('queue_running') or queue.get('queue_pending'))

def wait_idle(seconds=1200):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if queue_idle():
            return
        time.sleep(1)
    raise RuntimeError('ComfyUI remains busy; refusing service interruption')

def llm_idle(base):
    if bench.http(base, '/health').get('in_flight', 0):
        raise RuntimeError('LLM has active requests; refusing interruption: ' + base)

def process_stop(proc):
    if proc and proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=ROOT / 'build-deepinfer/bin/radiance')
    parser.add_argument('--home', type=Path, default=ROOT / 'build-deepinfer/radiance_home')
    parser.add_argument('--out', type=Path, default=HERE / 'results/shared-snapshot-c1')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--run', action='store_true', help='Authorize this reversible benchmark execution')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    if not args.run:
        print('Prepared C1 snapshot coexistence A/B; add --run to execute. No changes made.')
        return
    if args.out.exists() and any(args.out.iterdir()):
        raise RuntimeError('Choose an empty output directory to preserve existing measurements')
    if not args.binary.is_file() or not (args.home / 'kernels/libr4d.so').is_file():
        raise RuntimeError('Isolated binary/home missing')
    original = bench.metadata()
    if any(original['services'].get(s) != 'active' for s in bench.SERVICES):
        raise RuntimeError('This comparison requires production Radiance and ComfyUI initially active')
    if not queue_idle():
        raise RuntimeError('ComfyUI has existing work; refusing benchmark')
    llm_idle(PRODUCTION)
    try:
        bench.http(CANDIDATE, '/health')
    except Exception:
        pass
    else:
        raise RuntimeError('Candidate port 18080 is already serving; refusing to use it')
    args.out.mkdir(parents=True)
    bench.save(args.out / 'host-before.json', original)
    bench.save(args.out / 'protocol.json', {'concurrency': 1, 'max_context': 114656,
        'headroom_mib': 11264, 'batch_tokens': 2048, 'images_per_variant': args.repeats,
        'llm_kind': 'code', 'prompt_tokens_target': 8192, 'output_tokens': 128,
        'identical_repeated_prefix': True, 'generation_warmup': False,
        'workflow': 'existing remote text encoder/local VAE, explicitly allowed',
        'note': 'First image and first LLM request remain cold; later LLM rows measure reuse. No prefix-cache reset during a variant.'})
    proc = child = None
    changed = False
    def interrupted(signum, frame):
        raise KeyboardInterrupt('signal %d' % signum)
    oldterm = signal.signal(signal.SIGTERM, interrupted)
    oldint = signal.signal(signal.SIGINT, interrupted)
    try:
        # Recheck immediately before service mutation.
        if not queue_idle():
            raise RuntimeError('New ComfyUI work detected; refusing benchmark')
        llm_idle(PRODUCTION)
        subprocess.run(['systemctl', 'stop', 'radiance-swift.service'], check=True)
        changed = True
        for label, snapshot in [('baseline', False), ('snapshot', True)]:
            dest = args.out / label
            dest.mkdir()
            shared.free_models(dest)  # includes queue check and verified <=128 MiB torch allocation
            env = bench.runtime_env()
            # Prevent caller experiment flags from contaminating the matched baseline.
            for key in list(env):
                if key.startswith('RADIANCE_EXP_'):
                    del env[key]
            env['RADIANCE_HOME'] = str(args.home.resolve())
            if snapshot:
                env['RADIANCE_EXP_DFLASH_SNAPSHOT'] = '1'
            command = [str(args.binary.resolve()), '--model', str(ROOT / 'models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad'),
                '--tp', '1', '--max-model-len', '114656', '--kv-cache-dtype', 'fp8',
                '--max-num-seqs', '1', '--max-num-batched-tokens', '2048',
                '--gpu-headroom-mib', '11264', '--served-model-name', 'radiance-experiment',
                '--api-key', 'local', '--host', '127.0.0.1', '--port', '18080']
            bench.save(dest / 'invocation.json', {'argv': command, 'experiment_env':
                {'RADIANCE_EXP_DFLASH_SNAPSHOT': '1'} if snapshot else {}, 'home': env['RADIANCE_HOME'],
                'services': {s: bench.state(s) for s in bench.SERVICES}})
            with (dest / 'server.log').open('w') as log:
                proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                shared.healthy(CANDIDATE, '/health', seconds=240)
                if proc.poll() is not None:
                    raise RuntimeError('Candidate exited during startup')
                bench.save(dest / 'stats-before.json', bench.http(CANDIDATE, '/stats'))
                comfycmd = [sys.executable, str(HERE / 'bench-comfy.py'), '--run', '--allow-template-local-vae',
                    '--out', str(dest / 'coexistence'), '--repeats', str(args.repeats), '--with-llm',
                    '--llm-base', CANDIDATE, '--llm-kind', 'code', '--llm-reuse-prefix',
                    '--llm-prompt-tokens', '8192', '--llm-output-tokens', '128']
                bench.save(dest / 'comfy-invocation.json', {'argv': comfycmd})
                print('START ' + label, flush=True)
                with (dest / 'coexistence.log').open('w') as clog:
                    child = subprocess.Popen(comfycmd, cwd=ROOT, env=bench.runtime_env(), stdout=clog, stderr=subprocess.STDOUT)
                    if child.wait() != 0:
                        raise RuntimeError('Coexistence workload failed: ' + label)
                    child = None
                llm_idle(CANDIDATE)
                bench.save(dest / 'stats-after.json', bench.http(CANDIDATE, '/stats'))
                bench.save(dest / 'host-after.json', bench.metadata())
                process_stop(proc)
                proc = None
    finally:
        # Ignore additional signals while restoring; never interrupt another user's queued work.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        errors = []
        if child and child.poll() is None:
            child.send_signal(signal.SIGINT)
            try:
                child.wait(timeout=700)  # llm_load drains its final HTTP request (timeout 600 s)
            except subprocess.TimeoutExpired:
                process_stop(child)
        process_stop(proc)  # only our isolated candidate process
        if changed:
            try:
                wait_idle()
                shared.free_models(args.out)
                subprocess.run(['systemctl', 'stop', 'comfyui.service'], check=True)
                for service in reversed(bench.SERVICES):  # original Radiance first, then ComfyUI
                    subprocess.run(['systemctl', 'start' if original['services'][service] == 'active' else 'stop', service], check=True)
                    if original['services'][service] == 'active':
                        shared.healthy(PRODUCTION if 'radiance' in service else COMFY,
                                       '/health' if 'radiance' in service else '/queue', seconds=240)
            except Exception as exc:
                errors.append({'error_type': type(exc).__name__, 'message': str(exc)})
        bench.save(args.out / 'host-after.json', bench.metadata())
        bench.save(args.out / 'restoration.json', {'ok': not errors and all(bench.state(s) == original['services'][s] for s in bench.SERVICES),
            'errors': errors, 'original': original['services'], 'final': {s: bench.state(s) for s in bench.SERVICES}})
        signal.signal(signal.SIGTERM, oldterm)
        signal.signal(signal.SIGINT, oldint)
        if errors:
            raise RuntimeError('Restoration incomplete; inspect restoration.json; user work was not interrupted')

if __name__ == '__main__':
    main()
