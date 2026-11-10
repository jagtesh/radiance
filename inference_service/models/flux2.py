"""Flux2 latent layout, text conditioning and resolution-aware sampling."""
from .diffusion import Diffusion
from ..torch_runtime import encode_remote_text


class Flux2(Diffusion):
    def __init__(self, worker, *, model, vae):
        super().__init__(worker)
        self.load_model(model)
        self.load_vae(vae)

    def encode(self, prompt, *, port):
        return encode_remote_text(prompt, port=port, wire=self.wire)

    def add_references(self, positive, images):
        from comfy_extras.nodes_edit_model import ReferenceLatent
        from comfy_extras.nodes_flux import FluxKontextImageScale
        for image in images:
            pixels = FluxKontextImageScale.execute(image)[0]
            reference = self.encode_image(pixels)
            positive = ReferenceLatent.execute(positive, reference)[0]
        return positive

    def sample_flux(self, latent, positive, *, seed, steps, width, height, sampler):
        from comfy_extras.nodes_custom_sampler import BasicGuider, RandomNoise, KSamplerSelect, SamplerCustomAdvanced
        from comfy_extras.nodes_flux import Flux2Scheduler
        noise = RandomNoise.execute(seed)[0]
        guider = BasicGuider.execute(self.model, positive)[0]
        sampler = KSamplerSelect.execute(sampler)[0]
        sigmas = Flux2Scheduler.execute(steps, width, height)[0]
        return SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent)[0]
