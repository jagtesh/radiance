"""FireRed editing engine with conventional transformer/VAE residency."""
from .diffusion import Diffusion


class FireRed(Diffusion):
    def __init__(self, worker, *, model, vae, text_encoder):
        super().__init__(worker)
        stable = self.extension("radiance_firered_stable", "firered_stable_loader.py")
        self.model, self.vae = stable.FireRedStableModelLoader().load(model, vae)
        self.load_clip(text_encoder, family="qwen_image")

    def shift_sampling(self, shift):
        from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
        self.model, = ModelSamplingAuraFlow().patch_aura(self.model, shift, "flow")

    def normalize_cfg(self, strength):
        from comfy_extras.nodes_cfg import CFGNorm
        self.model = CFGNorm.execute(self.model, strength, pre_cfg=False)[0]

    def scale_reference(self, pixels):
        from comfy_extras.nodes_flux import FluxKontextImageScale
        return FluxKontextImageScale.execute(pixels)[0]

    def encode_edit(self, prompt, pixels):
        from comfy_extras.nodes_qwen import TextEncodeQwenImageEditPlus
        references = pixels if isinstance(pixels, list) else [pixels]
        if not 1 <= len(references) <= 3:
            raise ValueError("FireRed supports one to three reference images")
        return TextEncodeQwenImageEditPlus.execute(self.clip, prompt, self.vae,
            **{f"image{i+1}": image for i, image in enumerate(references)})[0]
