"""Krea identity edit with Mac Pro conditioning/VAE and local diffusion."""
from ..image_requests import parse_image_request
from ..models.krea2 import Krea2
from .loras import LoRAStack
from ..mac_aux import MacVAE, grounded_encode
from ..torch_runtime import png_base64, image_tensor

INPUT_KIND = "image"


def parse_request(body, service_id):
    # Original ResolutionSelector: 2:3 at one megapixel, rounded to multiples of 8.
    return parse_image_request(body, service_id, width=840, height=1256, steps=10,
                               max_pixels=1536**2, dimension_multiple=8)


class Workflow:
    def __init__(self, worker):
        self.engine = Krea2(worker, model="krea2_turbo_quark_mxfp4.safetensors", vae=None)
        self.mac_config = worker["mac_auxiliary"]
        self.engine.vae = MacVAE(self.engine.wire, self.mac_config)
        self.loras = LoRAStack(self.engine, worker["lora_profiles"], worker["default_lora_profile"],
                               required=worker.get("required_loras", []))
        self.engine.enable_identity_edit()

    def generate(self, request):
        self.loras.select(request.lora_profile)
        pixels = image_tensor(request.image_b64)
        source = self.engine.encode_image(pixels)
        target = self.engine.sd3_latent(request.width, request.height)
        model = self.engine.identity_model(source, target, pixels,
            ref_boost=4, ref_boost_a=1, fit_mode="fit")
        positive, negative = grounded_encode(self.engine.wire, self.engine.edit, pixels, request.prompt, "",
            grounding_px=768, encoder_url=self.mac_config["encoder_url"])
        samples = self.engine.sample(target, positive, negative, seed=request.seed,
            steps=request.steps, cfg=1, sampler="euler", scheduler="simple", denoise=1, model=model)
        images = self.engine.decode(samples)
        return png_base64(images[0])
