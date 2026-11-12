#!/usr/bin/env python3
"""Render/apply llama-swap's dynamic shared-GPU or text-only mode."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import yaml
import radiance_profiles


def render(mode, concurrency):
    if concurrency is not None and not 1 <= concurrency <= 32:
        raise ValueError('text concurrency must be between 1 and 32')
    config = yaml.safe_load((ROOT / 'deploy/llama-swap/config.yaml').read_text())
    policy_path = ROOT / 'deploy/llama-swap/gpu-policy.json'
    policy = json.loads(policy_path.read_text())
    image_models = policy['image_models']
    sources = radiance_profiles.catalog_profiles(ROOT)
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
            # The critic route is off in this mode (--critic-concurrency 0), so its ID goes; the
            # other per-ID parameter sets, such as the fixed-sampling IDs, stay.
            by_id = (model.get('filters') or {}).get('setParamsByID') or {}
            kept = {k: v for k, v in by_id.items() if 'request_class' not in v}
            model.pop('filters', None)
            if kept:
                model['filters'] = {'setParamsByID': kept}
        elif mode == 'text':
            del config['models'][name]
            continue
        elif name in image_models:
            # Keep shared defaults intact; the generated command carries the dynamic policy.
            profile = json.loads(sources[name].read_text())
            disabled_native = (profile.get('kind') == 'radiance' and
                               '--disabled-model-reason' in profile.get('command', []))
            if disabled_native:
                profile.pop('dynamic_gpu_policy', None)
                profile.pop('shared_gpu_memory', None)
            else:
                profile['dynamic_gpu_policy'] = str(policy_path)
            if not disabled_native and profile.get('kind') != 'radiance-image':
                raise ValueError('image routes require native radiance-image profiles')
        else:
            continue
        config['models'][name] = radiance_profiles.apply(model, radiance_profiles.validate(profile))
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
    parser.add_argument('--output', type=Path, default=ROOT / 'runtime/llama-swap/active.yaml')
    parser.add_argument('--apply', action='store_true', help='stop/restart llama-swap using the generated mode')
    args = parser.parse_args()
    if args.apply and args.output.resolve() != (ROOT / 'runtime/llama-swap/active.yaml'):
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
