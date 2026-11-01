"""Kroma 0.3 MXFP4 enhancement with the original 0.25 denoise."""
from ..common import APIError
from ..image_requests import parse_image_request
from ..models.krea2 import Krea2
from ..torch_runtime import png_base64, image_tensor

INPUT_KIND = "image"


def parse_request(body, service_id):
    if body.get("size", "auto") != "auto":
        raise APIError(400, "unsupported_parameter", "Enhancement preserves input dimensions")
    return parse_image_request(body, service_id, width=1024, height=1024, steps=12, max_pixels=1536**2)


class Workflow:
    def __init__(self, worker):
        self.engine = Krea2(worker, model="kroma_v03_turbo_quark_mxfp4.safetensors", vae="qwen_image_vae.safetensors")

    def generate(self, request):
        pixels = image_tensor(request.image_b64)
        if pixels.shape[1] * pixels.shape[2] > 1536**2:
            raise ValueError("Enhancement input exceeds 1536 squared pixels")
        positive = self.engine.encode(request.prompt, port=8201)
        negative = self.engine.zero_conditioning(positive)
        latent = self.engine.encode_image(pixels)
        samples = self.engine.sample(latent, positive, negative, seed=request.seed,
            steps=request.steps, cfg=1, sampler="euler", scheduler="simple", denoise=0.25)
        images = self.engine.decode(samples)
        return png_base64(images[0])
