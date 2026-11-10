"""Qwen Image 2.1 reference-image editing workflow."""
import math

from ..image_requests import parse_image_request
from ..models.qwen_image_2_1 import QwenImage2_1
from ..torch_runtime import png_base64, image_tensor, fit_reference_tensor

INPUT_KIND = "image"
MAX_REFERENCE_IMAGES = 16


def parse_request(body, service_id):
    return parse_image_request(body, service_id, width=512, height=512, steps=25,
                               max_pixels=1536**2, dimension_multiple=32)


class Workflow:
    def __init__(self, worker):
        self.engine = QwenImage2_1(worker, model="qwen_image_2_1_quark_mxfp4.safetensors",
                                  vae="qwen_image_2.1_vae_bf16.safetensors")
        self.engine.enable_cache(device="auto", dtype="default")

    def generate(self, request):
        references = request.images_b64 or (request.image_b64,)
        canvas = (request.width, request.height) if request.size_explicit else None
        resolution = math.sqrt(request.width * request.height) if canvas else 512
        pixels = [image_tensor(image, canvas_size=canvas) if i == 0 and canvas else
                  fit_reference_tensor(image_tensor(image), resolution, 32, method="lanczos")
                  for i, image in enumerate(references)]
        # Every reference is already letterboxed onto the model grid. Disable
        # the encoder's secondary resize so it cannot stretch padded references.
        positive, negative, latent = self.engine.encode(request.prompt, images=pixels, resolution=0)
        samples = self.engine.sample(latent, positive, negative, seed=request.seed,
            steps=request.steps, cfg=1, sampler="euler", scheduler="simple", denoise=1)
        images = self.engine.decode(samples)
        return png_base64(images[0])
