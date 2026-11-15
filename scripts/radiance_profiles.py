#!/usr/bin/env python3
"""Turn a launch profile into the llama-swap command that starts radiance directly.

Profiles under deploy/llama-swap/profiles stay the source of truth. Generators call
`launch()` and write its result into a model's `cmd` and `env`; nothing sits between
llama-swap and the engine at run time.

With the memory manager on (radiance.conf `mem-manager = on`, docs/MEMORY_PRESSURE.md
Stage 4) the engines arbitrate the card among themselves through the board, so no
lease flag is appended and every model may coexist: the router's matrix is one
co-resident set and each model's concurrencyLimit is what the engine itself admits
plus what it lets wait (--max-queued-requests + --max-waiting-requests), so the
router never queues ahead of the engine. With `mem-manager = off` (a rollback) the
GpuLease flags (--gpu-policy, --gpu-peak-mib, --image-first-virtual-kv,
--shared-gpu-device) are appended from the profile keys as before.

    radiance_profiles.py show PROFILE      print the resolved cmd and env
    radiance_profiles.py sync [--check]    rewrite deploy/llama-swap/config.yaml
"""
import argparse
import configparser
import json
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
PORT_MACRO = '${PORT}'
KINDS = ('radiance', 'radiance-image')
# Flags this module derives from profile keys; a profile must not also spell them.
DERIVED_FLAGS = ('--gpu-policy', '--gpu-peak-mib', '--image-first-virtual-kv',
                 '--shared-gpu-device', '--shared-gpu-min-headroom-mib')
_PORT = '__RADIANCE_PORT__'


class ProfileError(ValueError):
    pass


SETTINGS = 'radiance.conf'


def settings(served_name, root=ROOT):
    """The options radiance.conf gives the engine serving `served_name`, as the engine applies
    them (core/config.cpp load_config_file): [global], then the section the model's `use =` names,
    then [model:NAME]. Keys are option names with their "--"; values are strings."""
    path = Path(root) / SETTINGS
    if not path.exists():
        return {}
    # strict=False: a repeatable option (model-meta) may appear several times in a section; this
    # reader needs only scalar settings, and keeps the last.
    parser = configparser.ConfigParser(inline_comment_prefixes=('#', ';'), interpolation=None, strict=False)
    parser.optionxform = str
    try:
        parser.read_string(path.read_text())
    except configparser.Error as error:
        raise ProfileError(f'{path}: {error}') from None
    order = ['global']
    model = f'model:{served_name}' if served_name else None
    if model and parser.has_section(model):
        use = parser.get(model, 'use', fallback=None)
        if use:
            if not parser.has_section(use):
                raise ProfileError(f'{path}: [{model}] uses [{use}], which does not exist')
            order.append(use)
        order.append(model)
    out = {}
    for section in order:
        if parser.has_section(section):
            for key, value in parser.items(section):
                if key != 'use':
                    out['--' + key] = value
    return out


def mem_manager(root=ROOT):
    """radiance.conf's [global] mem-manager: 'on' (the built-in default) or 'off'."""
    value = settings(None, root).get('--mem-manager', 'on')
    if value not in ('on', 'off'):
        raise ProfileError(f'{SETTINGS}: mem-manager must be on or off, not {value!r}')
    return value


def option(command, name, default, served=None, root=ROOT):
    """An integer option as the engine will see it: the command line, else radiance.conf."""
    from_file = settings(served if served is not None else served_name(command), root)
    if name in command:
        index = command.index(name)
        text = command[index + 1] if index + 1 < len(command) else ''
    elif name in from_file:
        text = from_file[name]
    else:
        return default
    try:
        return int(text)
    except ValueError:
        raise ProfileError(f'{name} requires an integer value') from None


def concurrency_limit(command, root=ROOT):
    """What the engine admits plus what it lets wait in order: the router's concurrencyLimit with
    the memory manager on, so the router never queues ahead of the engine and the engine sees
    every request line (--max-queued-requests defaults to 8 x --max-num-seqs, and
    --max-waiting-requests to 32, as in core/config.cpp)."""
    seqs = option(command, '--max-num-seqs', 256, root=root)
    queued = option(command, '--max-queued-requests', 0, root=root) or 8 * max(1, seqs)
    waiting = option(command, '--max-waiting-requests', 32, root=root)
    return queued + waiting


def coresident(names):
    """The matrix set every model is in: subset semantics (internal/matrix/doc.go) make any
    combination of them allowed to run at once, so the router never evicts one for another."""
    return {'co-resident': ' & '.join(names)}


def served_name(command):
    """The --served-model-name a command passes, or None."""
    if '--served-model-name' in command:
        index = command.index('--served-model-name')
        if index + 1 < len(command):
            return command[index + 1]
    return None


def _fill(text, values):
    try:
        return text.format_map(values)
    except (KeyError, IndexError, ValueError) as error:
        raise ProfileError(f'unresolvable placeholder in {text!r}: {error}') from None


def _positive(value):
    return type(value) is int and value > 0


def validate_policy(path):
    """Check the policy fields the engine's lease logic depends on."""
    if not isinstance(path, str) or not Path(path).is_absolute():
        raise ProfileError('dynamic_gpu_policy must be an absolute policy path')
    try:
        policy = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise ProfileError(f'cannot read GPU policy {path}: {error}') from None
    if not isinstance(policy, dict):
        raise ProfileError('GPU policy must be an object')
    for key in ('safety_mib', 'minimum_kv_mib', 'admission_timeout_seconds'):
        if not _positive(policy.get(key)):
            raise ProfileError(f'dynamic GPU {key} must be positive')
    if 'minimum_context_tokens' in policy and not _positive(policy['minimum_context_tokens']):
        raise ProfileError('dynamic GPU minimum_context_tokens must be positive')
    for key in ('device', 'state_directory'):
        if not isinstance(policy.get(key), str) or not Path(policy[key]).is_absolute():
            raise ProfileError(f'dynamic GPU {key} must be an absolute path')
    return policy


def validate(profile, config_path=None):
    """Validate a profile object; raise ProfileError describing the first problem."""
    if not isinstance(profile, dict):
        raise ProfileError('profile must be an object')
    if type(profile.get('enabled', True)) is not bool:
        raise ProfileError('enabled must be a boolean')
    if not isinstance(profile.get('id'), str) or not profile['id']:
        raise ProfileError('profile requires an id')
    kind = profile.get('kind')
    if kind == 'pytorch':
        raise ProfileError('PyTorch HTTP/pipe serving was retired; use a native radiance-image profile')
    if kind == 'comfyui':
        raise ProfileError('ComfyUI services were retired with the Python launcher; '
                           'use a native radiance-image profile')
    if kind not in KINDS:
        raise ProfileError('profile kind must be radiance or radiance-image')
    command = profile.get('command')
    if not isinstance(command, list) or not command or any(not isinstance(x, str) for x in command) or not command[0]:
        raise ProfileError('command must be a nonempty argument array')
    for flag in DERIVED_FLAGS:
        if flag in command:
            raise ProfileError(f'{flag} is derived from the profile; remove it from command')
    environment = profile.get('environment', {})
    if not isinstance(environment, dict) or any(
            not isinstance(k, str) or not k or '=' in k or '\0' in k or not isinstance(v, str) or '\0' in v
            for k, v in environment.items()):
        raise ProfileError('environment must map valid names to string values')
    # Resolve everything now so a malformed launch fails at generation time.
    values = {'root': str(ROOT), 'port': '5800', 'config_path': str(config_path or '')}
    for part in command:
        _fill(part, values)
    for value in environment.values():
        _fill(value, {'root': str(ROOT)})

    peak = profile.get('peak_vram_mib')
    if kind == 'radiance-image' and not _positive(peak):
        raise ProfileError('native image peak_vram_mib must be a positive integer')
    dynamic = profile.get('dynamic_gpu_policy')
    image_first = profile.get('image_first_virtual_kv', False)
    if type(image_first) is not bool:
        raise ProfileError('image_first_virtual_kv must be a boolean')
    if image_first and (kind != 'radiance' or dynamic is None):
        raise ProfileError('image_first_virtual_kv requires a Radiance profile with dynamic_gpu_policy')
    if dynamic is not None:
        policy = validate_policy(dynamic)
        if kind == 'radiance-image' and peak <= policy['safety_mib']:
            raise ProfileError('native image peak must exceed the safety margin')

    # An option's value as the engine will see it: the command line, else radiance.conf.
    from_file = settings(served_name(command))

    def argument(name, default):
        if name in command:
            text = command[command.index(name) + 1] if command.index(name) + 1 < len(command) else ''
        elif name in from_file:
            text = from_file[name]
        else:
            return default
        try:
            return int(text)
        except ValueError:
            raise ProfileError(f'{name} requires an integer value') from None

    shared = profile.get('shared_gpu_memory')
    if shared is not None:
        if kind != 'radiance' or not isinstance(shared, dict):
            raise ProfileError('shared_gpu_memory requires a Radiance profile')
        if not isinstance(shared.get('device'), str) or not Path(shared['device']).is_absolute():
            raise ProfileError('shared_gpu_memory device must be an absolute sysfs path')
        minimum = shared.get('minimum_headroom_mib')
        if not _positive(minimum):
            raise ProfileError('shared_gpu_memory minimum_headroom_mib must be positive')
        if argument('--gpu-headroom-mib', None) is None or argument('--tp', 1) != 1:
            raise ProfileError('shared_gpu_memory requires single-GPU headroom configuration')
        if minimum > argument('--gpu-headroom-mib', 0):
            raise ProfileError('shared GPU minimum exceeds its reservation')
    if kind == 'radiance' and argument('--max-queued-requests', None) is not None:
        choices = argument('--max-n', max(8, argument('--max-num-seqs', 1)))
        if choices > argument('--max-queued-requests', 8):
            raise ProfileError('Radiance max-n must not exceed max-queued-requests')
    return profile


def load(path):
    """Read and validate a profile file. Adds `config_path` (its absolute path)."""
    path = Path(path).resolve()
    try:
        profile = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ProfileError(f'cannot read profile {path}: {error}') from None
    validate(profile, path)
    profile['config_path'] = str(path)
    return profile


def arguments(profile, port, *, root=ROOT, manager=None):
    """Resolved argv for one launch, including the flags derived from profile keys. `manager` is
    radiance.conf's mem-manager when None; only 'off' appends the GpuLease flags."""
    validate(profile, profile.get('config_path'))
    if not profile.get('enabled', True):
        raise ProfileError('service is disabled: ' + profile.get('disabled_reason', 'disabled in profile'))
    values = {'root': str(root), 'port': str(port), 'config_path': profile.get('config_path', '')}
    if 'config_path' not in profile and any('{config_path}' in part for part in profile['command']):
        raise ProfileError('{config_path} needs a profile loaded from a file')
    command = [_fill(part, values) for part in profile['command']]
    if (manager or mem_manager(root)) != 'off':
        return command
    policy = profile.get('dynamic_gpu_policy')
    if policy is not None:
        command += ['--gpu-policy', policy]
        # The peak marks an image lease; text models lease the remainder.
        if profile['kind'] == 'radiance-image':
            command += ['--gpu-peak-mib', str(profile['peak_vram_mib'])]
    if profile.get('image_first_virtual_kv', False):
        command.append('--image-first-virtual-kv')
    shared = profile.get('shared_gpu_memory')
    if shared is not None:
        command += ['--shared-gpu-device', shared['device'],
                    '--shared-gpu-min-headroom-mib', str(shared['minimum_headroom_mib'])]
    return command


def environment(profile, *, root=ROOT):
    """Resolved environment additions, in profile order."""
    return {key: _fill(value, {'root': str(root)}) for key, value in profile.get('environment', {}).items()}


def launch(profile, *, root=ROOT, manager=None):
    """Return (cmd, env) for a llama-swap model entry.

    cmd is one shell-quoted line with the listening port left as llama-swap's
    ${PORT} macro. env is a list of KEY=value strings for the model's `env:` key.
    """
    if any(_PORT in part for part in profile.get('command', ()) if isinstance(part, str)):
        raise ProfileError('reserved text ' + _PORT + ' in command')
    command = arguments(profile, _PORT, root=root, manager=manager)
    env = [f'{key}={value}' for key, value in environment(profile, root=root).items()]
    for text in (*command, *env):
        # llama-swap expands ${NAME} textually before it splits the command and
        # drops '#' comment lines; neither can be expressed as a literal argument.
        if '${' in text or '\n' in text or '\r' in text:
            raise ProfileError('arguments and environment cannot contain "${" or a line break: ' + repr(text))
    if not any(_PORT in part for part in command):
        raise ProfileError('command must pass {port} so llama-swap can assign the listening port')
    # The placeholder is shell-safe, so the macro stays outside any quoting.
    return shlex.join(command).replace(_PORT, PORT_MACRO), env


def apply(model, profile, *, root=ROOT, manager=None):
    """Return a copy of a llama-swap model entry whose cmd/env launch this profile. With the
    memory manager on, its concurrencyLimit is the engine's own admission plus its waiters."""
    manager = manager or mem_manager(root)
    cmd, env = launch(profile, root=root, manager=manager)
    result = {}
    for key, value in model.items():
        if key == 'env':
            continue
        result[key] = cmd if key == 'cmd' else value
        if key == 'cmd' and env:
            result['env'] = env
    if 'cmd' not in model:
        result = {'cmd': cmd, **({'env': env} if env else {}), **result}
    if manager != 'off' and profile.get('enabled', True):
        limit = concurrency_limit(arguments(profile, _PORT, root=root, manager=manager), root)
        result['concurrencyLimit'] = limit
    return result


def catalog_profiles(root=ROOT):
    """Model ID -> profile path for the checked-in catalog."""
    directory = Path(root) / 'deploy/llama-swap'
    names = json.loads((directory / 'model-profiles.json').read_text())
    return {model: directory / 'profiles' / name for model, name in names.items()}


def render_catalog(root=ROOT):
    """deploy/llama-swap/config.yaml with every cmd/env regenerated from its profile."""
    import yaml
    path = Path(root) / 'deploy/llama-swap/config.yaml'
    config = yaml.safe_load(path.read_text())
    profiles = catalog_profiles(root)
    if set(profiles) != set(config['models']):
        raise ProfileError('model-profiles.json and config.yaml list different models: '
                           + ', '.join(sorted(set(profiles) ^ set(config['models']))))
    manager = mem_manager(root)
    for name, model in config['models'].items():
        profile = load(profiles[name])
        if profile['id'] != name:
            raise ProfileError(f'{profiles[name].name}: profile id {profile["id"]!r} does not match model {name!r}')
        config['models'][name] = apply(model, profile, root=root, manager=manager)
    if manager != 'off':
        matrix = config.setdefault('routing', {}).setdefault('router', {}).setdefault('settings', {}).setdefault('matrix', {})
        matrix['sets'] = coresident(list(config['models']))
    return path, yaml.safe_dump(config, sort_keys=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='action', required=True)
    show = commands.add_parser('show', help='validate a profile and print its launch; never start it')
    show.add_argument('profile', type=Path)
    sync = commands.add_parser('sync', help='regenerate cmd/env in deploy/llama-swap/config.yaml')
    sync.add_argument('--check', action='store_true', help='fail if the file is out of date; write nothing')
    args = parser.parse_args()
    try:
        if args.action == 'show':
            profile = load(args.profile)
            if profile.get('enabled', True):
                cmd, env = launch(profile)
                print(json.dumps({'id': profile['id'], 'kind': profile['kind'], 'cmd': cmd, 'env': env}, indent=2))
            else:
                print(json.dumps({'id': profile['id'], 'kind': profile['kind'], 'enabled': False,
                                  'disabled_reason': profile.get('disabled_reason')}, indent=2))
            return
        path, text = render_catalog()
        if args.check:
            if path.read_text() != text:
                sys.exit(f'{path} is out of date; run scripts/radiance_profiles.py sync')
            return
        temporary = path.with_suffix('.tmp')
        temporary.write_text(text)
        temporary.replace(path)
        print(f'wrote {path}')
    except ProfileError as error:
        sys.exit(str(error))


if __name__ == '__main__':
    main()
