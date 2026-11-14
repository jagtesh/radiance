#!/usr/bin/env python3
"""Change a Krea LoRA profile's multipliers and have the running models pick it up.

The engine reads deploy/llama-swap/lora-profiles/krea2.json when a model starts, and with
--lora-delta it turns each stack into delta weights the first time the stack is used (a few
minutes), then keeps them on disk. This tool does the whole change in one go: edit the file,
restart the Krea models through the router, and render one small image per profile so the delta
weights are built now rather than on the next real request.

  lora-profile.py list
  lora-profile.py set skye RLY-thot_shot-KREA2-skye-v1-trigger-rlyskye=0.9 realism_engine_krea2_v3.1=1.0
  lora-profile.py set skye PornKrea2_epoch_10=0          # 0 removes it from the stack
  lora-profile.py build [PROFILE ...]                    # (re)build delta weights, all profiles by default
  lora-profile.py set ... --no-build                     # edit only

A LoRA is named by its file name without .safetensors; any unambiguous part of the name works.
This is configuration tooling, not inference: every image is rendered by the radiance engine.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / 'deploy/llama-swap/lora-profiles/krea2.json'
LORAS = ROOT / 'models/loras'
ROUTER = 'http://127.0.0.1:8000'
# The models that read the profiles file, and the profile each uses when a request names none.
MODELS = ('krea2', 'krea2-skye', 'krea2-edit')
SUFFIX = '.safetensors'


def router_key():
    import yaml
    config = yaml.safe_load((ROOT / 'runtime/llama-swap/active.yaml').read_text())
    keys = config.get('apiKeys') or ['']
    return keys[0]


def call(path, body=None, method=None, timeout=1800):
    headers = {'Authorization': 'Bearer ' + router_key()}
    data = None
    if body is not None:
        headers['Content-Type'] = 'application/json'
        data = json.dumps(body).encode()
    request = urllib.request.Request(ROUTER + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def load():
    return json.loads(PROFILES.read_text())


def lora_file(name):
    """The adapter file a name or part of a name means."""
    files = sorted(p.name for p in LORAS.glob('*' + SUFFIX))
    exact = [f for f in files if f in (name, name + SUFFIX)]
    found = exact or [f for f in files if name.lower() in f.lower()]
    if len(found) != 1:
        raise SystemExit(f"'{name}' names {len(found)} adapter files under {LORAS}: "
                         + (', '.join(found) or 'none') + '\navailable: ' + ', '.join(files))
    return found[0]


def show(profiles):
    for name, stack in profiles.items():
        print(name + ':' + ('' if stack else '  (no LoRAs)'))
        for entry in stack:
            print(f"    {entry['strength']:<6g} {entry['filename'].removesuffix(SUFFIX)}")


def build(names):
    """Restart the Krea models and render one small image per profile through krea2."""
    for model in MODELS:
        call(f'/api/models/unload/{model}', method='POST', timeout=120)
    profiles = load()
    for name in names:
        if not profiles.get(name):
            print(f'{name}: no LoRAs, nothing to build')
            continue
        started = time.time()
        status, body = call('/v1/images/generations', {
            'model': 'krea2', 'prompt': 'a red cup', 'size': '512x512', 'n': 1, 'lora_profile': name})
        took = time.time() - started
        if status != 200:
            print(f'{name}: the engine refused it (HTTP {status}): {body[:300].decode(errors="replace")}')
            return 1
        print(f'{name}: ready in {took:.0f} s' + (' (built)' if took > 60 else ' (already built)'))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list')
    setter = sub.add_parser('set')
    setter.add_argument('profile')
    setter.add_argument('changes', nargs='+', metavar='LORA=MULTIPLIER')
    setter.add_argument('--no-build', action='store_true')
    builder = sub.add_parser('build')
    builder.add_argument('profiles', nargs='*')
    args = parser.parse_args()

    profiles = load()
    if args.command == 'list':
        show(profiles)
        return 0
    if args.command == 'build':
        unknown = [p for p in args.profiles if p not in profiles]
        if unknown:
            raise SystemExit('unknown profile: ' + ', '.join(unknown) + '; there are ' + ', '.join(profiles))
        return build(args.profiles or [p for p in profiles if profiles[p]])

    is_new = args.profile not in profiles
    stack = profiles.setdefault(args.profile, [])
    for change in args.changes:
        name, eq, value = change.rpartition('=')
        if not eq:
            raise SystemExit(f"'{change}' is not LORA=MULTIPLIER")
        try:
            strength = float(value)
        except ValueError:
            raise SystemExit(f"'{value}' is not a number") from None
        if abs(strength) > 16:
            raise SystemExit('a multiplier is between -16 and 16')
        filename = lora_file(name)
        stack[:] = [e for e in stack if e['filename'] != filename or strength != 0]
        entry = next((e for e in stack if e['filename'] == filename), None)
        if strength == 0:
            continue
        if entry:
            entry['strength'] = strength
        else:
            stack.append({'filename': filename, 'strength': strength})
    temporary = PROFILES.with_suffix('.json.new')
    temporary.write_text(json.dumps(profiles, indent=2) + '\n')
    temporary.replace(PROFILES)
    print(f'{args.profile} is now:')
    show({args.profile: stack})
    if is_new:
        print('a new profile: restart the MCP adapter (systemctl restart radiance-mcp) for clients to see its name')
    if args.no_build:
        print('not applied: the running models keep the old multipliers until they restart')
        return 0
    return build([args.profile])


if __name__ == '__main__':
    sys.exit(main())
