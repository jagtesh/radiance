"""Original Kroma 0.3 workflow, keeping the BF16 text encoder on CPU."""
from ..image_requests import parse_image_request
from ..models.krea2 import Krea2
from ..torch_runtime import png_base64


def parse_request(body, service_id):
    return parse_image_request(body, service_id, width=1024, height=1024, steps=12, max_pixels=1536**2)


class Workflow:
    def __init__(self, worker):
        self.engine = Krea2(worker, model="kroma-v0.3-turbo.safetensors", vae="qwen_image_vae.safetensors")
        self.engine.load_clip("qwen3vl_4b_bf16.safetensors", family="krea2", device="cpu")

    def generate(self, request):
        with self.engine.inference_mode():
            positive = self.engine.encode_local(request.prompt)
            negative = self.engine.zero_conditioning(positive)
            latent = self.engine.empty_latent(request.width, request.height)
            samples = self.engine.sample(latent, positive, negative, seed=request.seed,
                steps=request.steps, cfg=1, sampler="euler", scheduler="simple", denoise=1)
            images = self.engine.decode(samples)
            return png_base64(images[0])
