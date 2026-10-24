"""Archived INT8/local Qwen edit, preserving native reference resolution."""
from ..common import APIError
from ..image_requests import parse_image_request
from ..models.qwen_image_2_1 import QwenImage2_1
from ..torch_runtime import image_tensor, png_base64

INPUT_KIND = "image"


def parse_request(body, service_id):
    if body.get("size", "auto") != "auto":
        raise APIError(400, "unsupported_parameter", "This edit workflow uses source dimensions")
    return parse_image_request(body, service_id, width=1024, height=1024, steps=25, max_pixels=1536**2)


class Workflow:
    def __init__(self, worker):
        self.engine = QwenImage2_1(worker, model="qwen_image_2.1_int8_convrot.safetensors",
                                  vae="qwen_image_2.1_vae_bf16.safetensors")
        self.engine.load_clip("qwen3vl_8b_int8_convrot.safetensors", family="qwen_image")
        self.engine.enable_cache(device="auto", dtype="default")

    def generate(self, request):
        with self.engine.inference_mode():
            pixels = image_tensor(request.image_b64)
            if pixels.shape[1] * pixels.shape[2] > 1536**2:
                raise ValueError("Local Qwen edit source exceeds 1536 squared pixels")
            positive, negative, latent = self.engine.encode_with_local_clip(request.prompt, image=pixels, resolution=0)
            samples = self.engine.sample(latent, positive, negative, seed=request.seed,
                steps=request.steps, cfg=1, sampler="euler", scheduler="simple", denoise=1)
            return png_base64(self.engine.decode(samples)[0])
