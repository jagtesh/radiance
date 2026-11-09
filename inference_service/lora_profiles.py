"""Named model-only LoRA stacks shared by API configuration and MCP discovery."""
import json
import math
from pathlib import Path


def validate_stack(stack):
    if not isinstance(stack, list):
        raise ValueError("LoRA stack must be an ordered array")
    for lora in stack:
        if not isinstance(lora, dict) or set(lora) != {"filename", "strength"}:
            raise ValueError("each LoRA requires filename and strength")
        filename, strength = lora["filename"], lora["strength"]
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("LoRA filename must be nonempty")
        if type(strength) not in (int, float) or not math.isfinite(strength):
            raise ValueError("LoRA strength must be a finite number")


def load_profiles(path):
    profiles = json.loads(Path(path).read_text())
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("LoRA profiles must be a nonempty object of named stacks")
    for name, stack in profiles.items():
        if name == '__budget_idle__':
            raise ValueError('reserved internal LoRA profile name')
        if not name.strip() or len(name) > 64:
            raise ValueError("LoRA profile names must contain 1–64 characters")
        validate_stack(stack)
    return profiles


def resolve_profile(profiles, name):
    if not isinstance(name, str) or name not in profiles:
        raise ValueError("Unknown lora_profile; choose one of: " + ", ".join(profiles))
    return name
