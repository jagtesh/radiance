"""Original plain Krea workflow with optional Darkbrush styling and prompt expansion."""
from dataclasses import dataclass, asdict

from ..common import APIError
from ..image_requests import ImageRequest, parse_image_request
from ..models.krea2 import Krea2
from .loras import LoRAStack
from ..torch_runtime import png_base64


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
        self.engine = Krea2(worker, model="krea2_turbo_quark_mxfp4.safetensors", vae="qwen_image_vae.safetensors")
        self.loras = LoRAStack(self.engine, worker["lora_profiles"], worker["default_lora_profile"],
                               required=worker.get("required_loras", []))

    def generate(self, request):
        prompt = request.prompt
        if request.expand_prompt:
            raise APIError(503, "auxiliary_unavailable", "Prompt expansion needs a Mac Pro LLM endpoint; use expand_prompt=false")
        if request.darkbrush:
            prompt += ", "  # Preserve the original empty style-suffix concatenation.
        self.loras.select(request.lora_profile if request.lora_profile is not None else
                          "darkbrush" if request.darkbrush else None)
        positive = self.engine.encode(prompt, port=8201)
        negative = self.engine.zero_conditioning(positive)
        latent = self.engine.empty_latent(request.width, request.height)
        samples = self.engine.sample(latent, positive, negative, seed=request.seed,
            steps=request.steps, cfg=1, sampler="euler", scheduler="simple", denoise=1)
        return png_base64(self.engine.decode(samples)[0])
