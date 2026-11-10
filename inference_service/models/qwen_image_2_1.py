"""Qwen Image 2.1 text/reference conditioning and cache controls."""
from .diffusion import Diffusion
from ..mac_aux import MacVAE


class QwenImage2_1(Diffusion):
    def __init__(self, worker, *, model, vae):
        if vae != "qwen_image_2.1_vae_bf16.safetensors":
            raise ValueError("Qwen Image 2.1 requires its configured Mac Pro VAE")
        super().__init__(worker)
        loader = self.extension("radiance_quark_mxfp4", "quark_mxfp4/__init__.py")
        self.model, = loader.QuarkMXFP4Loader().load_unet(model)
        self.vae = MacVAE(self.wire, worker["mac_auxiliary"])
        self.remote = self.extension("radiance_qwen_remote", "qwen_remote_encoder/__init__.py")

    def encode(self, prompt, *, image=None, images=None, resolution=1024):
        if image is not None and images is not None:
            raise ValueError("Pass image or images, not both")
        references = images if images is not None else ([image] if image is not None else [])
        images = {f"image_{i + 1}": value for i, value in enumerate(references)} or None
        result = self.remote.TextEncodeQwenImage21Remote.execute(
            prompt, "", vae=self.vae if images else None,
            resolution=resolution, images=images)
        return result[0], result[1], result[2]

    def enable_cache(self, *, device, dtype):
        from comfy_extras.nodes_qwen import QwenImage21Cache
        self.model = QwenImage21Cache.execute(self.model, device, dtype)[0]
