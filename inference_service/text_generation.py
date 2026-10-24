"""Shared local text generation primitives, independent of image/video workflows."""


def expand_prompt(clip, prompt, *, seed, max_length, repetition_penalty, image=None, ltx=False):
    from comfy_extras.nodes_textgen import TextGenerate, TextGenerateLTX2Prompt
    node = TextGenerateLTX2Prompt if ltx else TextGenerate
    mode = {"sampling_mode": "on", "temperature": 0.7, "top_k": 64, "top_p": 0.95,
            "min_p": 0.05, "repetition_penalty": repetition_penalty, "seed": seed, "presence_penalty": 0}
    return node.execute(clip, prompt, max_length, mode, image=image,
        thinking=False, use_default_template=True, mtp="auto")[0]
