"""Deployment/catalog settings; no inference or workflow imports."""
from dataclasses import dataclass
import json
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Blueprint:
    name: str
    capability: str
    description: str

    def catalog(self):
        return {'blueprint': self.name, 'workflow_id': self.name,
                'capability': self.capability, 'description': self.description,
                'output_kind': 'video' if 'video' in self.capability else 'image',
                'requires_image': self.capability.startswith('image-'),
                'requires_prompt': self.name not in ('esrgan-upscale', 'krea2-anygles', 'krea2-anygles-loras'),
                'validation': 'served-by-llama-swap', 'version': '1'}


class Registry:
    def __init__(self, settings, router):
        self.default_blueprint = settings['default_workflow']
        self.blueprints = {name: Blueprint(name, **spec) for name, spec in settings['workflows'].items()}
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
