#!/usr/bin/env python3
"""Render/apply llama-swap's dynamic shared-GPU or text-only mode."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import yaml
from inference_service.config import load


def render(mode, concurrency):
    if concurrency is not None and not 1 <= concurrency <= 32:
        raise ValueError('text concurrency must be between 1 and 32')
    config = yaml.safe_load((ROOT / 'deploy/llama-swap/config.yaml').read_text())
    directory = ROOT / 'build/llama-swap/modes' / mode / f'c{concurrency if concurrency is not None else "auto"}'
    directory.mkdir(parents=True, exist_ok=True)
    policy_path = ROOT / 'deploy/llama-swap/gpu-policy.json'
    policy = json.loads(policy_path.read_text())
    image_models = policy.get('image_workflows', policy.get('image_peak_mib', {}))
    text = ['radiance-swift', 'radiance-qwen-amd']
    for name, model in list(config['models'].items()):
        if name in text:
            limit = concurrency if concurrency is not None else policy['text_concurrency_limits'][name]
            if type(limit) is not int or not 1 <= limit <= 32:
                raise ValueError('invalid configured text concurrency')
            profile = json.loads((ROOT / f'deploy/llama-swap/profiles/{name}-dynamic.json').read_text())
            command = profile['command']
            command[command.index('--max-num-seqs') + 1] = str(limit)
            command[command.index('--max-queued-requests') + 1] = str(max(16, limit * 2))
            model['concurrencyLimit'] = limit
            model.pop('filters', None)
        elif mode == 'text':
            del config['models'][name]
            continue
        elif name in image_models:
            # Keep shared defaults intact; generated profiles carry the dynamic policy.
            import shlex
            launch = shlex.split(model['cmd'])
            source = Path(launch[launch.index('--config') + 1])
            profile = json.loads(source.read_text())
            disabled_native = (profile.get('kind') == 'radiance' and
                               '--disabled-model-reason' in profile.get('command', []))
            if disabled_native:
                profile.pop('dynamic_gpu_policy', None)
                profile.pop('shared_gpu_memory', None)
            else:
                profile['dynamic_gpu_policy'] = str(policy_path)
            if not disabled_native and profile.get('kind') != 'radiance-image':
                worker = profile['worker']
                if 'lora_profiles_file' in worker:
                    worker['lora_profiles_file'] = str((source.parent / worker['lora_profiles_file']).resolve())
                # Account separately for driver, context and non-torch allocations.
                from inference_service.image_budget import reservation
                from inference_service.lora_profiles import load_profiles
                if 'lora_profiles_file' in worker:
                    worker['lora_profiles'] = load_profiles(worker['lora_profiles_file'])
                details = reservation(policy, profile)
                worker['max_torch_vram_gib'] = details.get('allocator_cap_mib', details['reservation_mib'] - 512) / 1024
                worker.pop('lora_profiles', None)
        else:
            continue
        path = directory / (name + '.json')
        staged = path.with_suffix('.tmp.json')
        staged.write_text(json.dumps(profile, indent=2) + '\n')
        load(staged)
        staged.replace(path)
        model['cmd'] = f'{ROOT}/build/llama-swap/venv/bin/python -m inference_service --config {path} --port ${{PORT}}'
    if mode == 'text':
        config['routing']['router']['settings']['matrix']['sets'] = {'text-only': ' | '.join(text)}
    paths = config.setdefault('upstream', {}).setdefault('ignorePaths', [])
    for pattern in ['^/admin/memory$']:
        if pattern not in paths:
            paths.append(pattern)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['shared', 'text'])
    parser.add_argument('--concurrency', type=int, help='override the policy limits for both text models')
    parser.add_argument('--output', type=Path, default=ROOT / 'build/llama-swap/active.yaml')
    parser.add_argument('--apply', action='store_true', help='stop/restart llama-swap using the generated mode')
    args = parser.parse_args()
    if args.apply and args.output.resolve() != (ROOT / 'build/llama-swap/active.yaml'):
        parser.error('--apply requires the service active.yaml output')
    config = render(args.mode, args.concurrency)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(yaml.safe_dump(config, sort_keys=False))
    temporary.replace(args.output)
    limits = {name: model['concurrencyLimit'] for name, model in config['models'].items() if name in ('radiance-swift', 'radiance-qwen-amd')}
    print(f'{args.mode} mode, text concurrency {limits}: {args.output}')
    if args.apply:
        subprocess.run(['systemctl', 'restart', 'llama-swap.service'], check=True)


if __name__ == '__main__':
    main()
