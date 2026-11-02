"""Ordered model-only LoRA composition for diffusion workflows."""
from ..lora_profiles import resolve_profile


def apply_loras(engine, loras):
    for lora in loras:
        engine.apply_lora(lora["filename"], lora["strength"])


class LoRAStack:
    def __init__(self, engine, profiles, default, *, required=()):
        self.engine = engine
        self.profiles = profiles
        self.default = default
        apply_loras(engine, required)
        self.base = engine.model
        self.current = None
        self.select()

    def select(self, name=None):
        name = resolve_profile(self.profiles, self.default if name is None else name)
        if name == self.current:
            return False
        previous = self.engine.model
        self.engine.model = self.base
        try:
            apply_loras(self.engine, self.profiles[name])
        except Exception:
            self.engine.model = previous
            raise
        self.current = name
        return True
