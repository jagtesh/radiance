"""Krea identity edit: grounded local encoding and explicit reference-model patch."""
from ..image_requests import parse_image_request
from ..models.krea2 import Krea2
from ..torch_runtime import png_base64, image_tensor

INPUT_KIND = "image"


def parse_request(body, service_id):
    # Original ResolutionSelector: 2:3 at one megapixel, rounded to multiples of 8.
    return parse_image_request(body, service_id, width=840, height=1256, steps=10,
                               max_pixels=1536**2, dimension_multiple=8)


class Workflow:
    def __init__(self, worker):
        self.engine = Krea2(worker, model="krea2_turbo_int8_convrot.safetensors", vae="qwen_image_vae.safetensors")
        self.engine.load_clip("qwen3vl_4b_fp8_scaled.safetensors", family="krea2")
        self.engine.apply_lora("krea2_identity_edit_v1_2.safetensors", 1)
        self.engine.enable_identity_edit()

    def generate(self, request):
        with self.engine.inference_mode():
            pixels = image_tensor(request.image_b64)
            source = self.engine.encode_image(pixels)
            target = self.engine.sd3_latent(request.width, request.height)
            model = self.engine.identity_model(source, target, pixels,
                ref_boost=4, ref_boost_a=1, fit_mode="fit")
            positive = self.engine.grounded_encode(request.prompt, pixels, grounding_px=768)
            negative = self.engine.grounded_encode("", pixels, grounding_px=768)
            samples = self.engine.sample(target, positive, negative, seed=request.seed,
                steps=request.steps, cfg=1, sampler="euler", scheduler="simple", denoise=1, model=model)
            images = self.engine.decode(samples)
            return png_base64(images[0])
