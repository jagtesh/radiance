"""Krea camera control with native SAM body geometry and Anygles spatial conditioning."""
from ..camera_requests import CameraRequest as Request, parse_camera_request
from ..models.krea2 import Krea2
from .loras import LoRAStack
from ..torch_runtime import image_tensor, png_base64

INPUT_KIND = "image"


def parse_request(body, service_id):
    return parse_camera_request(body, service_id, yaw=10, elevation=-30)


class Workflow:
    ADAPTER_STRENGTH = 1

    def __init__(self, worker):
        self.engine = Krea2(worker, model="krea2_turbo_quark_mxfp4.safetensors", vae="qwen_image_vae.safetensors")
        self.engine.load_clip("qwen3vl_4b_fp8_scaled.safetensors", family="krea2")
        self.loras = LoRAStack(self.engine, worker["lora_profiles"], worker["default_lora_profile"],
                               required=worker.get("required_loras", []))
        self.engine.enable_anygles("krea2_anygles_rank32.safetensors", strength=self.ADAPTER_STRENGTH)

    def generate(self, request):
        if self.loras.select(request.lora_profile):
            self.engine.enable_anygles("krea2_anygles_rank32.safetensors", strength=self.ADAPTER_STRENGTH)
        with self.engine.inference_mode():
            pixels = image_tensor(request.image_b64)
            source, normal, prompt, width, height = self.engine.camera_view(pixels,
                yaw=request.yaw, elevation=request.elevation, distance=request.distance,
                prompt=request.prompt, checkpoint="sam_3d_body_dinov3_bf16.safetensors")
            positive, control = self.engine.encode_anygles(source, normal, prompt,
                reference_max_edge=128, vlm_reference=True)
            negative = self.engine.encode_local("")
            model = self.engine.anygles_model(control, kv_cache=True)
            latent = self.engine.sd3_latent(width, height)
            samples = self.engine.sample(latent, positive, negative, seed=request.seed,
                steps=request.steps, cfg=1, sampler="euler", scheduler="simple", denoise=1, model=model)
            return png_base64(self.engine.decode(samples)[0])
