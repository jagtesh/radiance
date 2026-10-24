"""Anygles camera workflow with its distinct three-LoRA stack and 0.5 control adapter."""
from ..camera_requests import CameraRequest as Request, parse_camera_request
from ..models.krea2 import Krea2
from .krea2_anygles import Workflow as CameraWorkflow

INPUT_KIND = "image"


def parse_request(body, service_id):
    return parse_camera_request(body, service_id, yaw=-30, elevation=10)


class Workflow(CameraWorkflow):
    def __init__(self, worker):
        self.engine = Krea2(worker, model="krea2_turbo_int8_convrot.safetensors", vae="qwen_image_vae.safetensors")
        self.engine.load_clip("qwen3vl_4b_fp8_scaled.safetensors", family="krea2")
        # The original graph's text encoder connects to the base CLIP output,
        # bypassing the LoRA nodes' CLIP outputs. Preserve those actual edges.
        self.engine.apply_lora("RLY-thot_shot-KREA2-skye-v1-trigger-rlyskye.safetensors", 0.9)
        self.engine.apply_lora("PornKrea2_epoch_10.safetensors", 0.8)
        self.engine.apply_lora("realism_engine_krea2_v3.1.safetensors", 1)
        self.engine.enable_anygles("krea2_anygles_rank32.safetensors", strength=0.5)
