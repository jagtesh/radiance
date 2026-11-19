#!/usr/bin/env python3
"""List and change an image model's LoRA stacks in lora.conf, and render each changed one once.

lora.conf (core/gen/lora_conf.h) is the file radiance.conf names with `lora-conf`: [MODEL] lists
the model's LoRAs (NAME = FILE, a bare file name in its lora-dir) and each [MODEL:PROFILE] is a
stack, LORA = strength. The model re-reads the file when it changes, so a change needs no restart;
this tool edits the file in place (comments and order kept) and renders one small picture per
changed profile through radiance manager to check the engine takes it. A new profile's
krea2-PROFILE route appears on `systemctl reload radiance-manager`.

  lora-profile.py list
  lora-profile.py set skye skye=0.9 realism=1.0
  lora-profile.py set skye openkrea2=0                   # 0 removes it from the stack
  lora-profile.py set newone RLY-thot_shot-KREA2-new=0.8 # a file under lora-dir not yet listed: added to [krea2]
  lora-profile.py build [PROFILE ...]                    # render each profile once, all by default
  lora-profile.py set ... --no-build                     # edit only
  lora-profile.py --model krea2 --config PATH --manager URL ...

A LoRA is one of [MODEL]'s names, or any unambiguous part of a file name under the model's
lora-dir (then it is added to [MODEL] under its file's name). The manager's API key comes from
radiance.conf's api-keys-file and is never printed. This is configuration tooling, not inference:
every image is rendered by the radiance engine.
"""
import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manager_client  # noqa: E402

SUFFIX = '.safetensors'
NAME = re.compile(r'^[A-Za-z0-9_.-]{1,200}$')


def strip_comment(line):
    for i, c in enumerate(line):
        if c in '#;' and (i == 0 or line[i - 1] in ' \t'):
            return line[:i]
    return line


class LoraConf:
    """lora.conf as lines, so an edit keeps everything else as it was."""

    def __init__(self, path):
        self.path = path
        self.lines = path.read_text().splitlines()

    def sections(self):
        """[(name, header index, end index)] in file order."""
        heads = []
        for i, raw in enumerate(self.lines):
            s = strip_comment(raw).strip()
            if s.startswith('[') and s.endswith(']'):
                heads.append((s[1:-1].strip(), i))
        return [(n, i, heads[k + 1][1] if k + 1 < len(heads) else len(self.lines)) for k, (n, i) in enumerate(heads)]

    def entries(self, section):
        """[(key, value, line index)] of `section`."""
        for name, head, end in self.sections():
            if name == section:
                out = []
                for i in range(head + 1, end):
                    s = strip_comment(self.lines[i]).strip()
                    if '=' in s:
                        k, _, v = s.partition('=')
                        out.append((k.strip(), v.strip(), i))
                return out
        return None

    def profiles(self, model):
        return {n.split(':', 1)[1]: [(k, float(v)) for k, v, _ in self.entries(n)]
                for n, _, _ in self.sections() if n.startswith(model + ':')}

    def set(self, section, key, value):
        """Replace `key`'s line (value None: remove it), or add it after the section's last entry;
        a missing section is appended."""
        entries = self.entries(section)
        if entries is None:
            if value is None:
                return
            if self.lines and self.lines[-1].strip():
                self.lines.append('')
            self.lines += [f'[{section}]', f'{key} = {value}']
            return
        for k, _, i in entries:
            if k == key:
                if value is None:
                    del self.lines[i]
                else:
                    comment = self.lines[i][len(strip_comment(self.lines[i]).rstrip()):]
                    self.lines[i] = f'{key} = {value}{comment}'
                return
        if value is None:
            return
        head = next(h for n, h, _ in self.sections() if n == section)
        at = entries[-1][2] + 1 if entries else head + 1
        self.lines.insert(at, f'{key} = {value}')

    def save(self):
        temporary = self.path.with_suffix(self.path.suffix + '.new')
        temporary.write_text('\n'.join(self.lines) + '\n')
        temporary.replace(self.path)


def readers(conf, model):
    """The model whose lora-conf to edit, and the file."""
    have = {m: conf.get('model:' + m, 'lora-conf') or conf.get(conf.get('model:' + m, 'use'), 'lora-conf')
            or conf.get('global', 'lora-conf') for m in conf.models()}
    have = {m: f for m, f in have.items() if f}
    if not have:
        raise SystemExit(f'no [model:NAME] in {conf.path} has a lora-conf')
    if model is None:
        if len(have) != 1:
            raise SystemExit('several models have a lora-conf (' + ', '.join(sorted(have)) + '): choose one with --model')
        model = next(iter(have))
    if model not in have:
        raise SystemExit(f'[model:{model}] has no lora-conf')
    return model, conf.resolve(have[model])


def lora_name(lconf, model, loras, name):
    """[MODEL]'s name for `name`, adding a lora-dir file to [MODEL] when it is not listed yet."""
    listed = {k: v for k, v, _ in lconf.entries(model) or []}
    if name in listed:
        return name
    files = sorted(p.name for p in loras.glob('*' + SUFFIX))
    exact = [f for f in files if f in (name, name + SUFFIX)]
    found = exact or [f for f in files if name.lower() in f.lower()]
    if len(found) != 1:
        raise SystemExit(f"'{name}' is not one of [{model}]'s LoRAs ({', '.join(listed) or 'none'}) and names "
                         f"{len(found)} adapter files under {loras}: " + (', '.join(found) or 'none'))
    file = found[0]
    for k, v in listed.items():
        if v == file:
            return k
    key = file.removesuffix(SUFFIX)
    if not NAME.match(key):
        raise SystemExit(f'{file}: add it to [{model}] in {lconf.path} by hand, under a short name')
    lconf.set(model, key, file)
    print(f'added to [{model}]: {key} = {file}')
    return key


def show(profiles):
    for name, stack in profiles.items():
        print(name + ':' + ('' if stack else '  (no LoRAs)'))
        for lora, strength in stack:
            print(f'    {strength:<6g} {lora}')


def build(client, model, profiles, names):
    """Render one small picture per profile: the engine re-reads lora.conf on the request."""
    for name in names:
        if not profiles.get(name):
            print(f'{name}: no LoRAs, nothing to build')
            continue
        started = time.time()
        status, body = client.post('/v1/images/generations', {
            'model': model, 'prompt': 'a red cup', 'size': '512x512', 'n': 1, 'lora_profile': name})
        took = time.time() - started
        if status != 200:
            print(f'{name}: the engine refused it (HTTP {status}): {body[:300].decode(errors="replace")}')
            return 1
        print(f'{name}: ready in {took:.0f} s')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    manager_client.add_arguments(parser)
    parser.add_argument('--model', help='the model whose stacks to edit (default: the one with a lora-conf)')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list')
    setter = sub.add_parser('set')
    setter.add_argument('profile')
    setter.add_argument('changes', nargs='+', metavar='LORA=STRENGTH')
    setter.add_argument('--no-build', action='store_true')
    builder = sub.add_parser('build')
    builder.add_argument('profiles', nargs='*')
    args = parser.parse_args()

    conf = manager_client.Conf(args.config)
    model, path = readers(conf, args.model)
    loras = conf.resolve(conf.get('model:' + model, 'lora-dir') or conf.get(conf.get('model:' + model, 'use'), 'lora-dir')
                         or conf.get('global', 'lora-dir') or 'models/loras')
    lconf = LoraConf(path)
    profiles = lconf.profiles(model)

    def client():
        try:
            return manager_client.from_args(args)
        except manager_client.ManagerError as error:
            raise SystemExit(str(error))

    if args.command == 'list':
        print(f'# {path}: [{model}:PROFILE]')
        show(profiles)
        return 0
    if args.command == 'build':
        unknown = [p for p in args.profiles if p not in profiles]
        if unknown:
            raise SystemExit('unknown profile: ' + ', '.join(unknown) + '; there are ' + ', '.join(profiles))
        return build(client(), model, profiles, args.profiles or [p for p in profiles if profiles[p]])

    if not NAME.match(args.profile):
        raise SystemExit(f"'{args.profile}' is not a profile name (letters, digits, '_', '-', '.')")
    section = f'{model}:{args.profile}'
    is_new = args.profile not in profiles
    for change in args.changes:
        name, eq, value = change.rpartition('=')
        if not eq:
            raise SystemExit(f"'{change}' is not LORA=STRENGTH")
        try:
            strength = float(value)
        except ValueError:
            raise SystemExit(f"'{value}' is not a number") from None
        if abs(strength) > 16:
            raise SystemExit('a strength is between -16 and 16')
        key = lora_name(lconf, model, loras, name)
        lconf.set(section, key, None if strength == 0 else f'{strength:g}')
    lconf.save()
    profiles = LoraConf(path).profiles(model)
    print(f'{args.profile} is now:')
    show({args.profile: profiles.get(args.profile, [])})
    if is_new:
        print(f'a new profile: `systemctl reload radiance-manager` publishes its {model}-{args.profile} route')
    if args.no_build:
        return 0
    return build(client(), model, profiles, [args.profile])


if __name__ == '__main__':
    sys.exit(main())
