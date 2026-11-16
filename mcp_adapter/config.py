"""Deployment/catalog settings; no inference or workflow imports."""
from dataclasses import dataclass
import json
from pathlib import Path

from .lora_profiles import load_profiles, resolve_profile


@dataclass(frozen=True)
class Blueprint:
    name: str
    capability: str
    description: str
    lora_profiles: tuple[str, ...] = ()
    default_lora_profile: str | None = None
    max_reference_images: int = 1

    def __post_init__(self):
        if type(self.max_reference_images) is not int or self.max_reference_images < 1:
            raise ValueError("max_reference_images must be a positive integer")
        if not self.capability.startswith("image-") and self.max_reference_images != 1:
            raise ValueError("reference limits apply only to image-input workflows")

    def catalog(self):
        result = {'blueprint': self.name, 'workflow_id': self.name,
                'capability': self.capability, 'description': self.description,
                'output_kind': 'video' if 'video' in self.capability else 'image',
                'requires_image': self.capability.startswith('image-'),
                'requires_prompt': True,
                'validation': 'served-by-radiance-manager', 'version': '1'}
        if result["requires_image"]:
            result["max_reference_images"] = self.max_reference_images
        if self.lora_profiles:
            result.update(lora_profiles=list(self.lora_profiles), default_lora_profile=self.default_lora_profile)
        return result


def parse_ini(text):
    """radiance.conf as the manager reads it (manager/src/config.rs parse_ini): section -> [(key, value)].
    A comment starts a line with # or ; or follows whitespace; a repeated header appends."""
    sections, current = {}, None
    for raw in text.splitlines():
        line = raw
        for i, c in enumerate(line):
            if c in '#;' and (i == 0 or line[i - 1] in ' \t'):
                line = line[:i]
                break
        line = line.strip()
        if not line:
            continue
        if line.startswith('['):
            if not line.endswith(']'):
                raise ValueError(f'radiance.conf: bad section header {raw!r}')
            current = sections.setdefault(line[1:-1].strip(), [])
            continue
        if current is None or '=' not in line:
            raise ValueError(f'radiance.conf: expected name = value inside a section: {raw!r}')
        key, _, value = line.partition('=')
        current.append((key.strip(), value.strip()))
    return sections


def manager_catalog(path, keys=True):
    """Every ID radiance manager answers to under the settings file `path` (its served models,
    their aliases and the preset IDs), and its first API key (None without keys=True or a key file)."""
    path = Path(path)
    sections = parse_ini(path.read_text())

    def last(section, key, default=''):
        values = [v for k, v in sections.get(section, []) if k == key]
        return values[-1] if values else default

    def resolve(value):
        p = Path(value)
        return p if p.is_absolute() else path.parent / p
    ids = set()
    for name in sections:
        if not name.startswith('model:'):
            continue
        model = name[len('model:'):]
        if last('manager:' + model, 'enabled', 'on') in ('off', 'false', 'no', '0'):
            continue
        ids.add(model)
        ids.update(a.strip() for a in last('manager:' + model, 'aliases').split(',') if a.strip())
    presets = last('manager', 'presets')
    if presets:
        ids.update(k for k in json.loads(resolve(presets).read_text()) if not k.startswith('_'))
    key = None
    keyfile = last('manager', 'api-keys-file')
    if keys and keyfile:
        lines = [l.strip() for l in resolve(keyfile).read_text().splitlines()]
        key = next((l for l in lines if l and not l.startswith('#')), None)
    return ids, key


def listed_ids(router_url, api_key, timeout=5):
    """The IDs the running router lists in /v1/models (aliases included), or None if it is down."""
    import urllib.request
    request = urllib.request.Request(router_url.rstrip('/') + '/v1/models',
                                     headers={'Authorization': 'Bearer ' + api_key})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return {entry['id'] for entry in json.loads(response.read())['data']}
    except (OSError, ValueError, KeyError, TypeError):
        return None


class Registry:
    def __init__(self, settings, router_ids, catalog=None):
        self.default_blueprint = settings['default_workflow']
        self.blueprints = {}
        for name, spec in settings['workflows'].items():
            spec = dict(spec)
            profile_path = spec.pop('lora_profiles_file', None)
            if profile_path is not None:
                profiles = load_profiles(profile_path)
                default = resolve_profile(profiles, spec.get('default_lora_profile', 'default'))
                spec.update(lora_profiles=tuple(profiles), default_lora_profile=default)
            self.blueprints[name] = Blueprint(name, **spec)
        # A workflow name is a router ID and goes to the router as it is: the router resolves its own
        # aliases and per-ID parameter sets (qwen-edit and krea2-skye are IDs of the qwen-image and
        # krea2 processes), so router aliases must not turn one workflow into another here.
        self.aliases = dict(settings.get('aliases', {}))
        # The catalog is the manager's /v1/models when it answers, else what radiance.conf routes.
        known = catalog if catalog is not None else set(router_ids)
        if not set(self.blueprints) <= known:
            raise ValueError('MCP workflows must be present in the router catalog: '
                             + ', '.join(sorted(set(self.blueprints) - known)))
        self.resolve(self.default_blueprint)

    def resolve(self, name):
        name = self.aliases.get(name, name)
        if name not in self.blueprints:
            raise ValueError('Unknown workflow; call list_capabilities for available workflows')
        return name


def load(path):
    """The adapter's settings, the manager's API key (never logged) and the workflow registry."""
    settings = json.loads(Path(path).read_text())
    for key in ('wait_seconds', 'request_timeout', 'max_active_jobs', 'max_response_bytes'):
        if type(settings[key]) not in (int, float) or settings[key] <= 0:
            raise ValueError(f'{key} must be positive')
    ids, api_key = manager_catalog(settings['radiance_config'])
    catalog = listed_ids(settings['router_url'], api_key or '')
    return settings, api_key or '', Registry(settings, ids, catalog)
