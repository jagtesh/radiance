"""Kroma 0.3.1 Q4 workflow over the Krea architecture."""
from ..image_requests import parse_image_request
from ..models.krea2 import Krea2
from ..torch_runtime import png_base64


def parse_request(body, service_id):
    return parse_image_request(body, service_id, width=1024, height=1024, steps=8, max_pixels=1536**2)


class Workflow:
    def __init__(self, worker):
        self.engine = Krea2(worker, model="kroma-v0.3.1-turbo-opd-Q4_K_M.gguf", vae="qwen_image_vae.safetensors")

    def generate(self, request):
        with self.engine.inference_mode():
            positive = self.engine.encode(request.prompt, port=8201)
            negative = self.engine.zero_conditioning(positive)
            latent = self.engine.sd3_latent(request.width, request.height)
            samples = self.engine.sample(latent, positive, negative, seed=request.seed,
                steps=request.steps, cfg=1, sampler="euler", scheduler="simple", denoise=1)
            images = self.engine.decode_tiled(samples, tile_size=512, overlap=64)
            return png_base64(images[0])
