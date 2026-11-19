#!/usr/bin/env python3
"""Change a Krea LoRA profile's multipliers and have the running models pick it up.

The profiles file is the one radiance.conf names: each [model:NAME] section's image-aux-config JSON
gives a `lora_profiles_file` (deploy/lora-profiles/krea2.json for krea2), which the engine reads
when it starts, loading a stack's adapter files from disk when a request first names it. This tool does the whole change in one go: edit the file, then, through radiance
manager, wait until each model that reads the file is idle, stop it (it saves its KV and exits; the
next request starts it with the new file), and render one small picture with the profile to check
the engine takes it.

  lora-profile.py list
  lora-profile.py set skye RLY-thot_shot-KREA2-skye-v1-trigger-rlyskye=0.9 realism_engine_krea2_v3.1=1.0
  lora-profile.py set skye OpenKrea2_epoch_10=0          # 0 removes it from the stack
  lora-profile.py build [PROFILE ...]                    # load and render each profile once, all by default
  lora-profile.py set ... --no-build                     # edit only
  lora-profile.py --config PATH --manager URL ...        # another settings file or manager

A LoRA is named by its file name without .safetensors; any unambiguous part of the name works.
krea2-edit and the krea2-<profile> IDs are routes to the krea2 process (deploy/manager/routes.toml,
one generated per profile), not processes of their own. The manager's API key comes from radiance.conf's api-keys-file and is
never printed. This is configuration tooling, not inference: every image is rendered by the
radiance engine.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manager_client  # noqa: E402

SUFFIX = '.safetensors'


def readers(conf):
    """{model: profiles file} for every [model:NAME] whose image-aux-config names a lora_profiles_file."""
    out = {}
    for model in conf.models():
        aux = conf.get('model:' + model, 'image-aux-config')
        if not aux:
            continue
        path = conf.resolve(aux)
        try:
            spec = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise SystemExit(f'[model:{model}] image-aux-config {path}: {error}')
        if spec.get('lora_profiles_file'):
            out[model] = (path.parent / spec['lora_profiles_file']).resolve()
    if not out:
        raise SystemExit(f'no [model:NAME] in {conf.path} names a lora_profiles_file in its image-aux-config')
    files = set(out.values())
    if len(files) != 1:
        raise SystemExit('the models name different profiles files: '
                         + ', '.join(f'{m}: {p}' for m, p in sorted(out.items())))
    return out


def lora_file(loras, name):
    """The adapter file a name or part of a name means."""
    files = sorted(p.name for p in loras.glob('*' + SUFFIX))
    exact = [f for f in files if f in (name, name + SUFFIX)]
    found = exact or [f for f in files if name.lower() in f.lower()]
    if len(found) != 1:
        raise SystemExit(f"'{name}' names {len(found)} adapter files under {loras}: "
                         + (', '.join(found) or 'none') + '\navailable: ' + ', '.join(files))
    return found[0]


def show(profiles):
    for name, stack in profiles.items():
        print(name + ':' + ('' if stack else '  (no LoRAs)'))
        for entry in stack:
            print(f"    {entry['strength']:<6g} {entry['filename'].removesuffix(SUFFIX)}")


def wait_idle(client, model, poll_s, timeout_s):
    """Until `model` has nothing in flight or held (or is not running)."""
    t0 = time.time()
    while True:
        w = client.worker(model)
        if w is None or w.get('state') == 'stopped' or (not w.get('in_flight') and not w.get('held')):
            return
        if time.time() - t0 > timeout_s:
            raise SystemExit(f'{model} is still busy after {timeout_s:.0f} s; nothing was restarted')
        time.sleep(poll_s)


def build(client, models, profiles, names, poll_s, idle_timeout_s):
    """Stop each reader when idle, then render one small picture per profile through the first."""
    for model in models:
        wait_idle(client, model, poll_s, idle_timeout_s)
        status, body = client.control(f'/manager/stop?model={model}')
        if status != 200:
            print(f'{model}: the manager refused the stop (HTTP {status}): {body[:300].decode(errors="replace")}')
            return 1
        print(f'{model}: stopped; its next start reads the new profiles')
    for name in names:
        if not profiles.get(name):
            print(f'{name}: no LoRAs, nothing to build')
            continue
        started = time.time()
        status, body = client.post('/v1/images/generations', {
            'model': models[0], 'prompt': 'a red cup', 'size': '512x512', 'n': 1, 'lora_profile': name})
        took = time.time() - started
        if status != 200:
            print(f'{name}: the engine refused it (HTTP {status}): {body[:300].decode(errors="replace")}')
            return 1
        print(f'{name}: ready in {took:.0f} s')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    manager_client.add_arguments(parser)
    parser.add_argument('--idle-poll-s', type=float, default=1.0, help=argparse.SUPPRESS)
    parser.add_argument('--idle-timeout-s', type=float, default=600.0,
                        help='how long to wait for a model to be idle before stopping it (default 600)')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list')
    setter = sub.add_parser('set')
    setter.add_argument('profile')
    setter.add_argument('changes', nargs='+', metavar='LORA=MULTIPLIER')
    setter.add_argument('--no-build', action='store_true')
    builder = sub.add_parser('build')
    builder.add_argument('profiles', nargs='*')
    args = parser.parse_args()

    conf = manager_client.Conf(args.config)
    reading = readers(conf)
    models = sorted(reading)
    path = next(iter(reading.values()))
    section = 'model:' + models[0]
    loras = conf.resolve(conf.get(section, 'lora-dir') or conf.get('global', 'lora-dir') or 'models/loras')
    profiles = json.loads(path.read_text())

    def client():
        try:
            return manager_client.from_args(args)
        except manager_client.ManagerError as error:
            raise SystemExit(str(error))

    if args.command == 'list':
        print(f'# {path} (read by {", ".join(models)})')
        show(profiles)
        return 0
    if args.command == 'build':
        unknown = [p for p in args.profiles if p not in profiles]
        if unknown:
            raise SystemExit('unknown profile: ' + ', '.join(unknown) + '; there are ' + ', '.join(profiles))
        return build(client(), models, profiles, args.profiles or [p for p in profiles if profiles[p]],
                     args.idle_poll_s, args.idle_timeout_s)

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
        filename = lora_file(loras, name)
        stack[:] = [e for e in stack if e['filename'] != filename or strength != 0]
        entry = next((e for e in stack if e['filename'] == filename), None)
        if strength == 0:
            continue
        if entry:
            entry['strength'] = strength
        else:
            stack.append({'filename': filename, 'strength': strength})
    temporary = path.with_suffix('.json.new')
    temporary.write_text(json.dumps(profiles, indent=2) + '\n')
    temporary.replace(path)
    print(f'{args.profile} is now:')
    show({args.profile: stack})
    if is_new:
        print('a new profile: restart the MCP adapter (systemctl restart radiance-mcp) for clients to see its name')
    if args.no_build:
        print('not applied: the running models keep the old multipliers until they restart')
        return 0
    return build(client(), models, profiles, [args.profile], args.idle_poll_s, args.idle_timeout_s)


if __name__ == '__main__':
    sys.exit(main())
