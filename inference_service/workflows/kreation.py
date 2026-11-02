"""Kreation workflow, composed explicitly over the reusable Krea2 engine."""
from ..image_requests import parse_image_request
from ..models.krea2 import Krea2
from .loras import LoRAStack
from ..torch_runtime import png_base64


def parse_request(body, service_id):
    return parse_image_request(body, service_id, width=768, height=768, steps=8,
                               max_pixels=1024 * 1024)


class Workflow:
    def __init__(self, worker):
        self.engine = Krea2(worker, model="krea2_turbo_quark_mxfp4.safetensors",
                            vae="qwen_image_vae.safetensors")
        self.loras = LoRAStack(self.engine, worker["lora_profiles"], worker["default_lora_profile"],
                               required=worker.get("required_loras", []))

    def generate(self, request):
        self.loras.select(request.lora_profile)
        positive = self.engine.encode(request.prompt, port=8201)
        negative = self.engine.zero_conditioning(positive)
        latent = self.engine.empty_latent(request.width, request.height)
        samples = self.engine.sample(latent, positive, negative,
            seed=request.seed, steps=request.steps, cfg=1.0,
            sampler="euler", scheduler="simple", denoise=1.0)
        images = self.engine.decode(samples)
        return png_base64(images[0])
