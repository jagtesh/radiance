"""Chroma1-HD workflow. Requires the original checkpoint; never substitutes weights."""
from ..image_requests import parse_image_request
from ..models.chroma import Chroma
from ..torch_runtime import png_base64


def parse_request(body, service_id):
    return parse_image_request(body, service_id, width=1024, height=1024, steps=40, max_pixels=1536**2)


class Workflow:
    def __init__(self, worker):
        self.engine = Chroma(worker, model="Chroma1-HD.safetensors", vae="ae.safetensors",
                             text_encoder="t5xxl_fp16.safetensors")
        self.engine.tokenizer_options(min_padding=0, min_length=0)
        self.engine.shift_sampling(1)

    def generate(self, request):
        with self.engine.inference_mode():
            positive = self.engine.encode_local(request.prompt)
            negative = self.engine.encode_local("blurry, low quality, artifacts")
            latent = self.engine.sd3_latent(request.width, request.height)
            samples = self.engine.sample_chroma(latent, positive, negative, seed=request.seed,
                steps=request.steps, cfg=3, sampler="euler", scheduler="beta")
            return png_base64(self.engine.decode(samples)[0])
