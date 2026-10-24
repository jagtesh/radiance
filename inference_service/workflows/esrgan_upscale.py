"""Four-times ESRGAN upscaling, preserving the uploaded image's alpha channel."""
from ..common import APIError
from ..image_requests import parse_image_request
from ..models.esrgan import ESRGAN
from ..torch_runtime import image_tensor, png_base64

INPUT_KIND = "image"
SUPPORTS_STEPS = False


def parse_request(body, service_id):
    if body.get("size", "auto") != "auto" or "steps" in body:
        raise APIError(400, "unsupported_parameter", "ESRGAN uses fixed 4x scaling and no sampling steps")
    body = {"prompt": "Upscale the input image", **body}
    return parse_image_request(body, service_id, width=512, height=512, steps=1, max_pixels=1536**2)


class Workflow:
    def __init__(self, worker):
        self.engine = ESRGAN(worker, model="4x-ESRGAN.pth")

    def generate(self, request):
        with self.engine.inference_mode():
            pixels = image_tensor(request.image_b64, preserve_alpha=True)
            if pixels.shape[1] * pixels.shape[2] > 1024**2:
                raise ValueError("Upscale input exceeds one megapixel")
            return png_base64(self.engine.upscale(pixels)[0])
