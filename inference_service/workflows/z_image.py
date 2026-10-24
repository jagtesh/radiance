"""Z-Image Turbo: the installed blueprint's eight-step text-to-image path."""
from ..image_requests import parse_image_request
from ..models.z_image import ZImage
from ..torch_runtime import png_base64


def parse_request(body, service_id):
    return parse_image_request(body, service_id, width=1024, height=1024, steps=8, max_pixels=1536**2)


class Workflow:
    def __init__(self, worker):
        self.engine = ZImage(worker,
            model="z_image_turbo_int8_convrot.safetensors", vae="ae.safetensors",
            text_encoder="qwen_3_4b.safetensors")

    def generate(self, request):
        with self.engine.inference_mode():
            positive = self.engine.encode(request.prompt)
            negative = self.engine.zero_conditioning(positive)
            latent = self.engine.sd3_latent(request.width, request.height)
            samples = self.engine.sample(latent, positive, negative, seed=request.seed,
                steps=request.steps, cfg=1, sampler="res_multistep", scheduler="simple", denoise=1)
            images = self.engine.decode_tiled(samples, tile_size=512, overlap=64)
            return png_base64(images[0])
