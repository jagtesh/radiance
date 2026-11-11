#!/usr/bin/env python3
"""Stage native image profiles and a copy of an existing llama-swap policy; never deploy."""
import argparse
import copy
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def path(value):
    p = Path(value).expanduser()
    return (ROOT / p).resolve() if not p.is_absolute() else p.resolve()


def assignments(values, selected, integer=False):
    result = {}
    for value in values:
        key, sep, val = value.partition('=')
        if not sep or key not in selected or not val:
            raise ValueError('override must be SELECTED_MODEL=VALUE: ' + value)
        if key in result:
            raise ValueError('duplicate override: ' + key)
        if integer:
            val = int(val)
            if val <= 0:
                raise ValueError('override must be positive: ' + value)
        result[key] = val
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', default='build/llama-swap/active.yaml')
    ap.add_argument('--manifest', default='deploy/llama-swap/native-images.json')
    ap.add_argument('--output', default='build/llama-swap/native-images')
    ap.add_argument('--models', nargs='+', required=True,
                    help='explicit model IDs to replace; no default cutover set')
    ap.add_argument('--binary', help='native executable (defaults to manifest)')
    ap.add_argument('--python', default='build/llama-swap/venv/bin/python',
                    help='existing control-plane launcher interpreter')
    ap.add_argument('--gpu-policy', help='override all selected profiles; otherwise inherit base profile policy')
    for name in ('model-path', 'aux-path', 'home-path', 'lora-dir', 'batch-tokens',
                 'context-tokens', 'gpu-memory-mib', 'peak-vram-mib', 'max-pixels', 'max-refs'):
        ap.add_argument('--' + name, action='append', default=[], metavar='MODEL=VALUE')
    args = ap.parse_args()
    base_path, output = path(args.base), path(args.output)
    if output == base_path or output in base_path.parents:
        raise ValueError('output must be a separate staging directory')
    if len(args.models) != len(set(args.models)):
        raise ValueError('duplicate selected model IDs')
    manifest = json.loads(path(args.manifest).read_text())
    if manifest.get('schema_version') != 1:
        raise ValueError('unsupported manifest schema')
    base = yaml.safe_load(base_path.read_text())
    staged = copy.deepcopy(base)
    selected = set(args.models)
    for mid in selected:
        if mid not in manifest['models'] or mid not in base['models']:
            raise ValueError('model must exist in manifest and base config: ' + mid)
    overrides = {}
    for key in ('model_path', 'aux_path', 'home_path', 'lora_dir', 'batch_tokens',
                'context_tokens', 'gpu_memory_mib', 'peak_vram_mib', 'max_pixels', 'max_refs'):
        overrides[key] = assignments(getattr(args, key), selected,
                                    key not in ('model_path', 'aux_path', 'home_path', 'lora_dir'))
    binary = path(args.binary or manifest['binary'])
    python = path(args.python)
    for executable in (binary, python):
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise ValueError('executable missing or not executable: ' + str(executable))
    profiles = {}
    for mid in args.models:
        spec = copy.deepcopy(manifest['models'][mid])
        for key, values in overrides.items():
            if mid in values:
                spec[{'model_path': 'model', 'aux_path': 'aux', 'home_path': 'home'}.get(key, key)] = values[mid]
        for key in ('model', 'aux', 'home', 'lora_dir'):
            if key not in spec:
                continue
            spec[key] = str(path(spec[key]))
            artifact = Path(spec[key])
            if not (artifact.is_dir() if key in ('home', 'lora_dir') else artifact.is_file()):
                raise ValueError(f'{mid}: missing {key}: {artifact}')
        command = [str(binary), '--model', spec['model'], '--host', '127.0.0.1',
                   '--port', '{port}', '--served-model-name', mid, '--tp', '1',
                   '--radiance-home', spec['home'], '--kernels', 'r4d',
                   '--max-num-seqs', '1', '--max-n', '1', '--max-queued-requests', '32',
                   '--admission-policy', 'wait', '--image-aux-config', spec['aux']]
        for key, flag in (('batch_tokens', '--max-num-batched-tokens'),
                          ('context_tokens', '--max-model-len'), ('gpu_memory_mib', '--gpu-memory-mib'),
                          ('max_pixels', '--image-gen-max-pixels'), ('max_refs', '--image-gen-max-refs'),
                          ('lora_dir', '--lora-dir')):
            if key in spec:
                command.extend([flag, str(spec[key])])
        profile = {'id': mid, 'kind': 'radiance-image', 'command': command,
                   'environment': {'RADIANCE_HOME': spec['home']},
                   'peak_vram_mib': spec['peak_vram_mib']}
        # Preserve the source mode's budget policy without guessing it from its name.
        previous = shlex.split(base['models'][mid]['cmd'])
        policy = args.gpu_policy
        if not policy and '--config' in previous:
            source = path(previous[previous.index('--config') + 1])
            policy = json.loads(source.read_text()).get('dynamic_gpu_policy')
        if policy:
            policy_path = path(policy)
            if not policy_path.is_file():
                raise ValueError('missing GPU policy: ' + str(policy_path))
            profile['dynamic_gpu_policy'] = str(policy_path)
        profiles[mid] = profile
        profile_path = output / 'profiles' / (mid + '.json')
        staged['models'][mid]['cmd'] = (shlex.join([str(python), '-m', 'inference_service',
                                                   '--config', str(profile_path), '--port']) + ' ${PORT}')
    # Validate everything before any writes; deliberately refuse to overwrite a stage.
    if output.exists():
        raise ValueError('staging output already exists; select a fresh --output: ' + str(output))
    from inference_service.config import load
    with tempfile.TemporaryDirectory(prefix='native-image-profiles-') as temporary:
        for mid, profile in profiles.items():
            candidate = Path(temporary) / (mid + '.json')
            candidate.write_text(json.dumps(profile))
            load(candidate)
    (output / 'profiles').mkdir(parents=True)
    for mid, profile in profiles.items():
        (output / 'profiles' / (mid + '.json')).write_text(json.dumps(profile, indent=2) + '\n')
    (output / 'config.yaml').write_text(yaml.safe_dump(staged, sort_keys=False))
    receipt = {'base': str(base_path), 'config': str(output / 'config.yaml'), 'models': args.models,
               'routing_preserved': staged.get('routing') == base.get('routing'),
               'groups_preserved': staged.get('groups') == base.get('groups'),
               'services_changed': False,
               'qualification': 'provisional measured envelopes; production co-residency not qualified',
               'warning': 'requires binary with HTTP image size/ref admission bounds; verify rejection and bounded peak VRAM before cutover'}
    (output / 'stage.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, yaml.YAMLError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
