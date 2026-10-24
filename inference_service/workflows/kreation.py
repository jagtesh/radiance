"""Kreation workflow, composed explicitly over the reusable Krea2 engine."""
from ..image_requests import parse_image_request
from ..models.krea2 import Krea2
from ..torch_runtime import png_base64


def parse_request(body, service_id):
    return parse_image_request(body, service_id, width=768, height=768, steps=8,
                               max_pixels=1024 * 1024)


class Workflow:
    def __init__(self, worker):
        self.engine = Krea2(worker, model="Krea-2-Turbo-Q4_K_M-4.93bpw.gguf",
                            vae="qwen_image_vae.safetensors")
        self.engine.apply_lora("RLY-thot_shot-KREA2-skye-v1-trigger-rlyskye.safetensors", 0.8)
        self.engine.apply_lora("PornKrea2_epoch_10.safetensors", 0.8)
        self.engine.apply_lora("realism_engine_krea2_v3.1.safetensors", 1.2)

    def generate(self, request):
        with self.engine.inference_mode():
            positive = self.engine.encode(request.prompt, port=8201)
            negative = self.engine.zero_conditioning(positive)
            latent = self.engine.empty_latent(request.width, request.height)
            samples = self.engine.sample(latent, positive, negative,
                seed=request.seed, steps=request.steps, cfg=1.0,
                sampler="euler", scheduler="simple", denoise=1.0)
            images = self.engine.decode_tiled(samples, tile_size=512, overlap=64)
            return png_base64(images[0])
