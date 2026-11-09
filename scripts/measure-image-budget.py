#!/usr/bin/env python3
"""Measure a no-LoRA workflow in an isolated private service. Does not update policy."""
import argparse
import base64
import io
import json
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference_service.config import load
from inference_service.dynamic_budget import descendants
from inference_service.gpu_budget import resident_client_memory
import runpy
multipart = runpy.run_path(str(ROOT / "scripts/smoke-llama-swap.py"))["multipart"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sizes', default='512x512,1024x1024')
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--allocator-cap-gib', type=float, default=15.5)
    args = parser.parse_args()
    from PIL import Image, ImageDraw
    args.output.mkdir(parents=True, exist_ok=True)
    config = load(args.profile)
    model = config['id']
    worker = config['worker']
    if worker.get('lora_profiles'):
        catalog = args.output.resolve() / 'empty-loras.json'
        catalog.write_text(json.dumps({'baseline': []}))
        worker['lora_profiles_file'] = str(catalog)
        worker['default_lora_profile'] = 'baseline'
        worker['required_loras'] = []
        worker.pop('lora_profiles', None)
    worker['max_torch_vram_gib'] = args.allocator_cap_gib
    policy_path = args.output.resolve() / 'measurement-policy.json'
    policy = json.loads((ROOT / 'deploy/llama-swap/gpu-policy.json').read_text())
    policy['image_workflows'][model].update(baseline_peak_mib=None, baseline_no_lora=False, reservation_mib_override=16384,
                                          allocator_cap_mib=args.allocator_cap_gib * 1024)
    policy['image_workflows'][model].pop('baseline_by_max_pixels', None)
    policy_path.write_text(json.dumps(policy, indent=2))
    config['dynamic_gpu_policy'] = str(policy_path)
    config.pop('config_path', None)
    profile = args.output.resolve() / 'measurement-profile.json'
    profile.write_text(json.dumps(config, indent=2))
    report = {'model': model, 'baseline_no_lora': True, 'required_loras_removed_for_baseline': True,
              'measurement_reservation_mib': 16384, 'measurement_allocator_cap_gib': args.allocator_cap_gib,
              'sampling_interval_target_ms': 10, 'workloads': []}
    log = (args.output / 'worker.log').open('wb')
    process = subprocess.Popen([str(ROOT / 'build/llama-swap/venv/bin/python'), '-m', 'inference_service',
        '--config', str(profile), '--port', '19001'], stdout=log, stderr=log, start_new_session=True)
    stopping = threading.Event()
    samples = []
    def sample():
        while not stopping.is_set():
            try:
                samples.append((time.monotonic(), resident_client_memory('0000:03:00.0', pids=descendants(process.pid))))
            except OSError:
                pass
            stopping.wait(0.01)
    sampler = threading.Thread(target=sample)
    sampler.start()
    base = 'http://127.0.0.1:19001'
    try:
        deadline = time.monotonic() + 300
        while True:
            if process.poll() is not None:
                raise RuntimeError('measurement worker exited; see worker.log')
            try:
                if json.load(urllib.request.urlopen(base + '/health', timeout=2))['ready']:
                    break
            except (OSError, ValueError):
                pass
            if time.monotonic() > deadline:
                raise RuntimeError('measurement readiness timed out')
            time.sleep(0.25)
        editing = model in ['krea2-edit', 'qwen-edit']
        for size in args.sizes.split(','):
            width, height = map(int, size.split('x'))
            start = time.monotonic()
            body = {'model': model, 'prompt': 'A blue ceramic cup on a wooden table beside a green plant, soft window light.', 'steps': args.steps, 'seed': 519}
            headers = {}
            if not editing or model == 'krea2-edit':
                body['size'] = size
            if editing:
                image = Image.new('RGB', (width, height), '#d0c8ac')
                draw = ImageDraw.Draw(image)
                draw.rectangle((width//3,height//3,2*width//3,2*height//3), fill='#2859ad')
                path = args.output / f'reference-{size}.png'
                image.save(path)
                payload, headers['Content-Type'] = multipart(body, path)
            else:
                payload = json.dumps(body).encode()
                headers['Content-Type'] = 'application/json'
            row = {'size': size, 'steps': args.steps, 'no_lora': True}
            try:
                req = urllib.request.Request(base + ('/v1/images/edits' if editing else '/v1/images/generations'), data=payload, headers=headers)
                result = json.load(urllib.request.urlopen(req, timeout=1200))
                data = base64.b64decode(result['data'][0]['b64_json'])
                image = Image.open(io.BytesIO(data))
                row.update(ok=True, output_dimensions=list(image.size))
                (args.output / f'output-{size}.png').write_bytes(data)
            except Exception as exc:
                row.update(ok=False, error=str(exc))
            time.sleep(0.15)
            row['elapsed_seconds'] = time.monotonic() - start
            row['sampled_private_peak_bytes'] = max((b for t,b in samples if t>=start), default=0)
            report['workloads'].append(row)
            (args.output / 'results.json').write_text(json.dumps(report, indent=2)+'\n')
            print(model, row, flush=True)
            if not row['ok']:
                break
    except Exception as exc:
        report['error'] = str(exc)
        print(model, report['error'], flush=True)
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        stopping.set()
        sampler.join()
        log.close()
        report['sampled_private_peak_bytes'] = max((b for _,b in samples), default=0)
        report['samples'] = len(samples)
        report['maximum_sampling_gap_ms'] = max((1000*(samples[i][0]-samples[i-1][0]) for i in range(1,len(samples))), default=0)
        report['torch_peak_records'] = [json.loads(line.split('GPU_WORKLOAD_PEAK ',1)[1]) for line in (args.output/'worker.log').read_text(errors='replace').splitlines() if line.startswith('GPU_WORKLOAD_PEAK ')]
        (args.output / 'results.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    import os
    main()
