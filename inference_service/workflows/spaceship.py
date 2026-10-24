"""Original plain Krea workflow with optional Darkbrush styling and prompt expansion."""
from dataclasses import dataclass, asdict

from ..common import APIError
from ..image_requests import ImageRequest, parse_image_request
from ..models.krea2 import Krea2
from ..torch_runtime import png_base64
from ..text_generation import expand_prompt


# Preserve the existing workflow's prompt-expansion instruction.
EXPANSION_INSTRUCTION = """You are an expert prompt engineer for text-to-image models. Your task is to expand the user's prompt into a highly effective image-generation prompt.

Think step by step about the request before writing the answer:
- What is the subject and mood?
- What visual styles, mediums, and lighting options would fit? Consider two or three alternatives and pick the one that best serves the caption.
- What composition, framing, and grounded details will help the text-to-image model?

Then output a single expanded prompt paragraph.

Follow these rules strictly:
1. **Faithfulness First:** Preserve all original subjects, actions, colors, and spatial relationships. Do not add new objects, props, characters, or animals unless the user clearly implies them.
2. **Practical T2I Structure:** Write a prompt that a text-to-image model can parse cleanly. Group subjects with their own attributes and actions. Use grounded phrasing for poses, interactions, and spatial layout.
3. **Style Planning Stays Internal:** Use your internal reasoning to choose style, medium, framing, and lighting. Do not emit planning tags or wrappers in the visible answer body.
4. **Text Rendering:** If the user requests visible text, quotes, labels, or typography, specify the exact text clearly and wrap requested words in quotes.
5. **Avoid Over-Specification:** Do not invent highly specific clothing, colors, materials, or scene details unless the input supports them.
6. **Structure:** Write one cohesive paragraph after the thinking block. No bullets, JSON, or markdown.
7. **Respect Existing Detail:** If the user's prompt is already detailed, lightly polish and finalize rather than heavily expanding — preserve their phrasing and direction.
8. **Respect the Human Form:** Treat depictions of people with dignity. Assume clothing covers genitals and intimate anatomy.
9. **Preserve User Medium:** When the user explicitly requests a medium (e.g. "photo of", "photograph of", "illustration of", "painting of", "sketch of", "3D render of"), honor it. Do not pivot to a different medium to avoid difficulty — match the user's stated intent.

User's Input:

"""


@dataclass(frozen=True)
class Request(ImageRequest):
    darkbrush: bool = False
    expand_prompt: bool = False


def parse_request(body, service_id):
    body = dict(body)
    darkbrush = body.pop("darkbrush", False)
    expand = body.pop("expand_prompt", False)
    if type(darkbrush) is not bool or type(expand) is not bool:
        raise APIError(400, "invalid_request", "darkbrush and expand_prompt must be booleans")
    options = parse_image_request(body, service_id, width=1024, height=1024, steps=8, max_pixels=1536**2)
    return Request(**asdict(options), darkbrush=darkbrush, expand_prompt=expand)


class Workflow:
    def __init__(self, worker):
        self.engine = Krea2(worker, model="krea2_turbo_fp8_scaled.safetensors", vae="qwen_image_vae.safetensors")
        self.engine.load_clip("qwen3vl_4b_fp8_scaled.safetensors", family="krea2")
        self.base = self.engine.model
        self.engine.apply_lora("krea2_darkbrush.safetensors", 0.8)
        self.styled = self.engine.model

    def generate(self, request):
        with self.engine.inference_mode():
            prompt = request.prompt
            if request.expand_prompt:
                prompt = expand_prompt(self.engine.clip, EXPANSION_INSTRUCTION + prompt,
                    seed=0, max_length=512, repetition_penalty=1.05)
            if request.darkbrush:
                prompt += ", "  # Preserve the original empty style-suffix concatenation.
            positive = self.engine.encode_local(prompt)
            negative = self.engine.zero_conditioning(positive)
            latent = self.engine.empty_latent(request.width, request.height)
            samples = self.engine.sample(latent, positive, negative, seed=request.seed,
                steps=request.steps, cfg=1, sampler="euler", scheduler="simple", denoise=1,
                model=self.styled if request.darkbrush else self.base)
            return png_base64(self.engine.decode(samples)[0])
