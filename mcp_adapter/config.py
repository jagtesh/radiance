"""Deployment/catalog settings; no inference or workflow imports."""
from dataclasses import dataclass
import json
from pathlib import Path

import yaml

from inference_service.lora_profiles import load_profiles, resolve_profile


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
                'requires_prompt': self.name not in ('esrgan-upscale', 'krea2-anygles', 'krea2-anygles-loras'),
                'validation': 'served-by-llama-swap', 'version': '1'}
        if result["requires_image"]:
            result["max_reference_images"] = self.max_reference_images
        if self.lora_profiles:
            result.update(lora_profiles=list(self.lora_profiles), default_lora_profile=self.default_lora_profile)
        return result


class Registry:
    def __init__(self, settings, router):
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
        self.aliases = {alias: name for name, spec in router['models'].items() for alias in spec.get('aliases', [])}
        self.aliases.update(settings.get('aliases', {}))
        if not set(self.blueprints) <= set(router['models']):
            raise ValueError('MCP workflows must be present in the router catalog')
        self.resolve(self.default_blueprint)

    def resolve(self, name):
        name = self.aliases.get(name, name)
        if name not in self.blueprints:
            raise ValueError('Unknown workflow; call list_capabilities for available workflows')
        return name


def load(path):
    settings = json.loads(Path(path).read_text())
    router = yaml.safe_load(Path(settings['router_config']).read_text())
    for key in ('wait_seconds', 'request_timeout', 'max_active_jobs', 'max_response_bytes'):
        if type(settings[key]) not in (int, float) or settings[key] <= 0:
            raise ValueError(f'{key} must be positive')
    return settings, router, Registry(settings, router)
