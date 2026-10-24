"""Qwen Image 2.1 text/reference conditioning and cache controls."""
from .diffusion import Diffusion


class QwenImage2_1(Diffusion):
    def __init__(self, worker, *, model, vae):
        super().__init__(worker)
        self.load_model(model)
        self.load_vae(vae)
        self.remote = self.extension("radiance_qwen_remote", "qwen_remote_encoder/__init__.py")

    def encode(self, prompt, *, image=None, resolution=1024):
        images = {"image_1": image} if image is not None else None
        result = self.remote.TextEncodeQwenImage21Remote.execute(
            prompt, "", vae=self.vae if image is not None else None,
            resolution=resolution, images=images)
        return result[0], result[1], result[2]

    def enable_cache(self, *, device, dtype):
        from comfy_extras.nodes_qwen import QwenImage21Cache
        self.model = QwenImage21Cache.execute(self.model, device, dtype)[0]

    def encode_with_local_clip(self, prompt, *, image=None, resolution=1024):
        from comfy_extras.nodes_qwen import TextEncodeQwenImage21
        images = {"image_1": image} if image is not None else None
        result = TextEncodeQwenImage21.execute(self.clip, prompt, "",
            vae=self.vae if image is not None else None, resolution=resolution, images=images)
        return result[0], result[1], result[2]
