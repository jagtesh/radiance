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
        self.required = required
        self.base = engine.model
        self.current = None
        self.select()

    def select(self, name=None):
        name = resolve_profile(self.profiles, self.default if name is None else name)
        if name == self.current:
            return False
        stack = self.profiles[name]
        filenames = {lora["filename"] for lora in stack}
        required = [lora for lora in self.required if lora["filename"] not in filenames]
        previous = self.engine.model
        self.engine.model = self.base
        try:
            apply_loras(self.engine, [*required, *stack])
        except Exception:
            self.engine.model = previous
            raise
        self.current = name
        return True
