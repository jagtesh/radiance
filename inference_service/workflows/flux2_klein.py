"""Flux2 Klein Q4 workflow, with its original four-step scheduler."""
from ..image_requests import parse_image_request
from ..models.flux2 import Flux2
from ..torch_runtime import png_base64, image_tensor

SUPPORTS_EDIT = True
# Flux2 accepts a sequence of reference latents; the shared upload budget bounds the body.
MAX_REFERENCE_IMAGES = None


def parse_request(body, service_id):
    return parse_image_request(body, service_id, width=1024, height=1024, steps=4, max_pixels=1536**2)


class Workflow:
    def __init__(self, worker):
        self.engine = Flux2(worker, model="flux-2-klein-4b-Q4_K_M.gguf", vae="flux2-vae.safetensors")

    def generate(self, request):
        with self.engine.inference_mode():
            positive = self.engine.encode(request.prompt, port=8200)
            references = request.images_b64 or ((request.image_b64,) if request.image_b64 else ())
            if references:
                positive = self.engine.add_references(positive, [image_tensor(x) for x in references])
            latent = self.engine.flux_latent(request.width, request.height)
            samples = self.engine.sample_flux(latent, positive, seed=request.seed, steps=request.steps,
                width=request.width, height=request.height, sampler="euler")
            images = self.engine.decode_tiled(samples, tile_size=512, overlap=64)
            return png_base64(images[0])
