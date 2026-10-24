"""Chroma model operations and explicit custom-sampler interface."""
from .diffusion import Diffusion


class Chroma(Diffusion):
    def __init__(self, worker, *, model, vae, text_encoder):
        super().__init__(worker)
        self.load_model(model)
        self.load_vae(vae)
        self.load_clip(text_encoder, family="chroma")

    def tokenizer_options(self, *, min_padding, min_length):
        from comfy_extras.nodes_cond import T5TokenizerOptions
        self.clip = T5TokenizerOptions.execute(self.clip, min_padding, min_length)[0]

    def shift_sampling(self, shift):
        from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
        self.model, = ModelSamplingAuraFlow().patch_aura(self.model, shift, "flow")

    def sample_chroma(self, latent, positive, negative, *, seed, steps, cfg, sampler, scheduler):
        from comfy_extras.nodes_custom_sampler import RandomNoise, CFGGuider, KSamplerSelect, BasicScheduler, SamplerCustomAdvanced
        noise = RandomNoise.execute(seed)[0]
        guider = CFGGuider.execute(self.model, positive, negative, cfg)[0]
        sampler = KSamplerSelect.execute(sampler)[0]
        sigmas = BasicScheduler.execute(self.model, scheduler, steps, 1)[0]
        return SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent)[0]
