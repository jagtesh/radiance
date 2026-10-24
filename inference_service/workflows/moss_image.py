"""MOSS SFT workflow with SD3 shift and single-layer guidance."""
from ..image_requests import parse_image_request
from ..models.moss_image import MossImage
from ..torch_runtime import png_base64


def parse_request(body, service_id):
    return parse_image_request(body, service_id, width=1024, height=1024, steps=30, max_pixels=1536**2)


class Workflow:
    def __init__(self, worker):
        self.engine = MossImage(worker, model="moss_image_sft_int8_convrot.safetensors",
                                vae="moss_image_vae_bf16.safetensors")
        self.engine.shift_sampling(5)
        self.engine.skip_layer_guidance(single_layers="22", double_layers="", start=0, end=1)

    def generate(self, request):
        with self.engine.inference_mode():
            positive = self.engine.encode(request.prompt, port=8202)
            negative = self.engine.encode("", port=8202)
            latent = self.engine.flux_latent(request.width, request.height)
            samples = self.engine.sample(latent, positive, negative, seed=request.seed,
                steps=request.steps, cfg=3, sampler="euler", scheduler="sgm_uniform", denoise=1)
            images = self.engine.decode_tiled(samples, tile_size=512, overlap=64)
            return png_base64(images[0])
