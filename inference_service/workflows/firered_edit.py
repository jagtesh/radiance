"""FireRed 1.1 eight-step editing workflow."""
from ..common import APIError
from ..image_requests import parse_image_request
from ..models.firered import FireRed
from ..torch_runtime import png_base64, image_tensor

INPUT_KIND = "image"
MAX_REFERENCE_IMAGES = 3


def parse_request(body, service_id):
    if body.get("size", "auto") != "auto":
        raise APIError(400, "unsupported_parameter", "FireRed derives size from the reference aspect ratio")
    return parse_image_request(body, service_id, width=1024, height=1024, steps=8, max_pixels=1536**2)


class Workflow:
    def __init__(self, worker):
        self.engine = FireRed(worker, model="firered-image-edit-1.1-int8-convrot.safetensors",
            vae="qwen_image_vae.safetensors", text_encoder="qwen_2.5_vl_7b_fp8_scaled.safetensors")
        self.engine.apply_lora("FireRed-Image-Edit-1.1-Lightning-8steps-v1.2.safetensors", 1)
        self.engine.shift_sampling(3.1)
        self.engine.normalize_cfg(1)

    def generate(self, request):
        with self.engine.inference_mode():
            references = request.images_b64 or (request.image_b64,)
            pixels = [self.engine.scale_reference(image_tensor(image)) for image in references]
            latent = self.engine.encode_image(pixels[0])
            positive = self.engine.encode_edit(request.prompt, pixels)
            negative = self.engine.encode_edit("", pixels)
            samples = self.engine.sample(latent, positive, negative, seed=request.seed,
                steps=request.steps, cfg=1, sampler="euler", scheduler="simple", denoise=1)
            images = self.engine.decode(samples)
            return png_base64(images[0])
