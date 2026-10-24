"""Qwen Image 2.1 reference-image editing workflow."""
from ..image_requests import parse_image_request
from ..models.qwen_image_2_1 import QwenImage2_1
from ..torch_runtime import png_base64, image_tensor

INPUT_KIND = "image"


def parse_request(body, service_id):
    if "size" in body and body["size"] != "auto":
        from ..common import APIError
        raise APIError(400, "unsupported_parameter", "Qwen edit derives its size from the reference image")
    return parse_image_request(body, service_id, width=512, height=512, steps=25, max_pixels=1536**2)


class Workflow:
    def __init__(self, worker):
        self.engine = QwenImage2_1(worker, model="qwen-image-2.1-UC-Q4_0.gguf",
                                  vae="qwen_image_2.1_vae_bf16.safetensors")
        self.engine.enable_cache(device="auto", dtype="default")

    def generate(self, request):
        with self.engine.inference_mode():
            pixels = image_tensor(request.image_b64)
            positive, negative, latent = self.engine.encode(request.prompt, image=pixels, resolution=512)
            samples = self.engine.sample(latent, positive, negative, seed=request.seed,
                steps=request.steps, cfg=1, sampler="euler", scheduler="simple", denoise=1)
            images = self.engine.decode_tiled(samples, tile_size=512, overlap=64)
            return png_base64(images[0])
