"""Ordered model-only LoRA composition for diffusion workflows."""


def apply_loras(engine, loras):
    for lora in loras:
        engine.apply_lora(lora["filename"], lora["strength"])
