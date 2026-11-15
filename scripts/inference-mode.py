#!/usr/bin/env python3
"""Render/apply llama-swap's shared or text-only mode.

With the memory manager on (radiance.conf `mem-manager = on`, docs/MEMORY_PRESSURE.md Stage 4)
every model may coexist: the matrix is one co-resident set, so the router never evicts one model
for another, and the engines claim the card from each other through the board (idle KV parks
first; the least recently used idle engine stops when the arithmetic requires it). Each model's
concurrencyLimit is the engine's --max-queued-requests plus --max-waiting-requests, so the router
never queues ahead of the engine and the engine sees every request line.

With `--mem-manager off` (or `mem-manager = off` in radiance.conf) the rollback configuration is
rendered: the GpuLease flags from deploy/llama-swap/gpu-policy.json and the exclusive matrix of
deploy/llama-swap/config.yaml, as before Stage 4.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import yaml
import radiance_profiles

# The matrix the router used before the memory manager: one model at a time, the router evicting.
LEGACY_SETS = {'exclusive-workflows': '+auto:orphans'}
TEXT = ['radiance-swift', 'radiance-qwen-amd']


def render(mode, concurrency, manager=None):
    if concurrency is not None and not 1 <= concurrency <= 32:
        raise ValueError('text concurrency must be between 1 and 32')
    manager = manager or radiance_profiles.mem_manager(ROOT)
    if manager not in ('on', 'off'):
        raise ValueError('mem-manager must be on or off')
    config = yaml.safe_load((ROOT / 'deploy/llama-swap/config.yaml').read_text())
    policy_path = ROOT / 'deploy/llama-swap/gpu-policy.json'
    policy = json.loads(policy_path.read_text())
    image_models = policy['image_models']
    sources = radiance_profiles.catalog_profiles(ROOT)
    for name, model in list(config['models'].items()):
        if name in TEXT:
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
            # Keep shared defaults intact; with the manager off the command carries the policy.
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
            if manager == 'off':
                continue
            profile = json.loads(sources[name].read_text())
        config['models'][name] = radiance_profiles.apply(model, radiance_profiles.validate(profile),
                                                         manager=manager)
    matrix = config['routing']['router']['settings']['matrix']
    if mode == 'text':
        matrix['sets'] = ({'text-only': ' | '.join(TEXT)} if manager == 'off'
                          else radiance_profiles.coresident(list(config['models'])))
    elif manager == 'off':
        matrix['sets'] = copy.deepcopy(LEGACY_SETS)
    else:
        matrix['sets'] = radiance_profiles.coresident(list(config['models']))
    paths = config.setdefault('upstream', {}).setdefault('ignorePaths', [])
    # Engine control is loopback-only and never proxied: /admin/memory (GpuLease, kept while the
    # rollback path exists) and /admin/mem with its orders (the memory manager).
    for pattern in ['^/admin/memory$', '^/admin/mem']:
        if pattern not in paths:
            paths.append(pattern)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=['shared', 'text'])
    parser.add_argument('--concurrency', type=int, help='override the policy limits for both text models')
    parser.add_argument('--mem-manager', choices=['on', 'off'],
                        help="render for the memory manager on or off (default: radiance.conf's mem-manager)")
    parser.add_argument('--output', type=Path, default=ROOT / 'runtime/llama-swap/active.yaml')
    parser.add_argument('--apply', action='store_true', help='stop/restart llama-swap using the generated mode')
    args = parser.parse_args()
    if args.apply and args.output.resolve() != (ROOT / 'runtime/llama-swap/active.yaml'):
        parser.error('--apply requires the service active.yaml output')
    config = render(args.mode, args.concurrency, args.mem_manager)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(yaml.safe_dump(config, sort_keys=False))
    temporary.replace(args.output)
    limits = {name: model['concurrencyLimit'] for name, model in config['models'].items() if name in TEXT}
    sets = config['routing']['router']['settings']['matrix']['sets']
    print(f'{args.mode} mode, mem-manager {args.mem_manager or radiance_profiles.mem_manager(ROOT)}, '
          f'text concurrency {limits}, matrix {list(sets)}: {args.output}')
    if args.apply:
        subprocess.run(['systemctl', 'restart', 'llama-swap.service'], check=True)


if __name__ == '__main__':
    main()
