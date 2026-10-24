"""Z-Image Turbo operations using the installed Comfy inference libraries."""
from .diffusion import Diffusion


class ZImage(Diffusion):
    def __init__(self, worker, *, model, vae, text_encoder):
        super().__init__(worker)
        self.load_model(model)
        self.load_vae(vae)
        self.text_encoder = text_encoder
        self.clip = None
        from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
        self.model, = ModelSamplingAuraFlow().patch_aura(self.model, 3)

    def encode(self, prompt):
        # CPU encoding keeps the local Qwen3 encoder out of the shared GPU.
        # Reload per request so it does not retain a full host copy while idle.
        import gc
        try:
            self.load_clip(self.text_encoder, family="lumina2", device="cpu")
            return self.encode_local(prompt)
        finally:
            self.clip = None
            gc.collect()
