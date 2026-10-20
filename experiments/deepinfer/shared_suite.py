#!/usr/bin/env python3
"""Sequential Comfy-only, Radiance-resident and active shared-GPU comparisons.

Benchmarks the actual saved workflow, explicitly labeled remote text/local VAE.
Run only after all dedicated suites have restored the production services.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('deepinfer_bench', HERE / 'bench.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def healthy(base, path, seconds=180):
    for _ in range(seconds):
        try:
            bench.http(base, path)
            return
        except Exception:
            time.sleep(1)
    raise RuntimeError('Service did not become healthy: ' + base)


def free_models(dest):
    queue = bench.http('http://127.0.0.1:8188', '/queue')
    if queue.get('queue_running') or queue.get('queue_pending'):
        raise RuntimeError('ComfyUI has work; refusing to unload models')
    bench.save(dest / 'unload-before.json', bench.http('http://127.0.0.1:8188', '/system_stats'))
    bench.http('http://127.0.0.1:8188', '/free', {'unload_models': True, 'free_memory': True}, allow_empty=True)
    # /free sets worker flags asynchronously; HTTP success does not establish GPU release.
    # Allow small persistent runtime allocations (observed 76 MiB after full unload),
    # while rejecting a retained multi-GiB diffusion model. Raw memory is saved above.
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        stats = bench.http('http://127.0.0.1:8188', '/system_stats')
        bench.save(dest / 'unload-after.json', stats)
        devices = [d for d in stats.get('devices', []) if d.get('type') != 'cpu']
        if devices and all(d.get('torch_vram_total', float('inf')) <= 128 * 1024 * 1024
                           for d in devices):
            return
        time.sleep(1)
    raise RuntimeError('ComfyUI model/cache memory did not unload before the next profile')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'results/shared-active')
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    original = bench.metadata()
    bench.save(args.out / 'host-before.json', original)
    queue = bench.http('http://127.0.0.1:8188', '/queue')
    if queue.get('queue_running') or queue.get('queue_pending'):
        raise RuntimeError('ComfyUI has existing work')
    if bench.http('http://127.0.0.1:8000', '/health').get('in_flight'):
        raise RuntimeError('Radiance has existing work')
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    bench.save(args.out / 'profile.json', {'workflow': 'existing Qwen Image 2.1 saved template',
        'text_encoder': 'remote', 'vae': 'local',
        'note': 'Actual discovered configuration. The intended remote-VAE profile is not available in the saved graph or installed node catalog.'})
    try:
        for label, active, resident in [('comfy-only', False, False),
                                         ('radiance-resident', False, True),
                                         ('radiance-active', True, True)]:
            dest = args.out / label
            if (dest / 'summary.json').exists():
                previous = json.loads((dest / 'summary.json').read_text())
                if previous.get('ok'):
                    continue
                raise RuntimeError('Existing unsuccessful results; choose a new --out directory')
            dest.mkdir(parents=True, exist_ok=True)
            free_models(dest)
            if resident:
                subprocess.run(['systemctl', 'start', 'radiance-swift.service'], check=True)
                healthy('http://127.0.0.1:8000', '/health')
            else:
                subprocess.run(['systemctl', 'stop', 'radiance-swift.service'], check=True)
                time.sleep(5)
            command = [sys.executable, str(HERE / 'bench-comfy.py'), '--run',
                '--allow-template-local-vae', '--out', str(dest), '--repeats', str(args.repeats)]
            if active:
                command += ['--with-llm', '--llm-base', 'http://127.0.0.1:8000',
                            '--llm-prompt-tokens', '2048', '--llm-output-tokens', '128']
            bench.save(args.out / (label + '-invocation.json'), {'argv': command,
                'services': {s: bench.state(s) for s in bench.SERVICES}})
            print('START ' + label, flush=True)
            subprocess.run(command, check=True)
    finally:
        # Releasing the diffusion process first ensures the original LLM reserve
        # can be allocated before ComfyUI becomes available again.
        subprocess.run(['systemctl', 'stop', 'comfyui.service'], check=False)
        time.sleep(5)
        restore_errors = []
        for service in reversed(bench.SERVICES):
            try:
                if original['services'][service] == 'active':
                    subprocess.run(['systemctl', 'start', service], check=True)
                    healthy('http://127.0.0.1:8000' if 'radiance' in service else 'http://127.0.0.1:8188',
                            '/health' if 'radiance' in service else '/queue')
                else:
                    subprocess.run(['systemctl', 'stop', service], check=True)
            except Exception as exc:
                restore_errors.append({'service': service, 'error_type': type(exc).__name__})
        bench.save(args.out / 'host-after.json', bench.metadata())
        if restore_errors:
            bench.save(args.out / 'restore-errors.json', restore_errors)
            raise RuntimeError('Some services could not be restored; see restore-errors.json')


if __name__ == '__main__':
    main()
