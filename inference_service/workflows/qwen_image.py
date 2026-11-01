"""Qwen Image 2.1 text-to-image workflow."""
from ..image_requests import parse_image_request
from ..models.qwen_image_2_1 import QwenImage2_1
from ..torch_runtime import png_base64


def parse_request(body, service_id):
    return parse_image_request(body, service_id, width=1024, height=1024, steps=25, max_pixels=1536**2)


class Workflow:
    def __init__(self, worker):
        self.engine = QwenImage2_1(worker, model="qwen_image_2_1_quark_mxfp4.safetensors",
                                  vae="qwen_image_2.1_vae_bf16.safetensors")

    def generate(self, request):
        positive, negative, _ = self.engine.encode(request.prompt, resolution=1024)
        latent = self.engine.empty_latent(request.width, request.height)
        samples = self.engine.sample(latent, positive, negative, seed=request.seed,
            steps=request.steps, cfg=1, sampler="euler", scheduler="simple", denoise=1)
        images = self.engine.decode(samples)
        return png_base64(images[0])
