"""Krea-specific tensor operations. No workflow choices, adapters or API policy."""
from ..torch_runtime import bootstrap, encode_remote_text


class Krea2:
    def __init__(self, worker, *, model, vae):
        self.nodes, paths, gguf, self.wire = bootstrap(worker)
        paths.get_full_path_or_raise("diffusion_models", model)
        paths.get_full_path_or_raise("vae", vae)
        loader = gguf.NODE_CLASS_MAPPINGS["UnetLoaderGGUF"]()
        self.model, = loader.load_unet(model)
        self.vae, = self.nodes.VAELoader().load_vae(vae)

    def apply_lora(self, filename, strength):
        self.model, = self.nodes.LoraLoaderModelOnly().load_lora_model_only(
            self.model, filename, strength)

    def inference_mode(self):
        import torch
        return torch.inference_mode()

    def encode(self, prompt, *, port):
        return encode_remote_text(prompt, port=port, wire=self.wire)

    def zero_conditioning(self, conditioning):
        negative, = self.nodes.ConditioningZeroOut().zero_out(conditioning)
        return negative

    def empty_latent(self, width, height):
        latent, = self.nodes.EmptyLatentImage().generate(width, height, 1)
        return latent

    def sample(self, latent, positive, negative, *, seed, steps, cfg, sampler, scheduler, denoise):
        samples, = self.nodes.KSampler().sample(self.model, seed, steps, cfg, sampler,
            scheduler, positive, negative, latent, denoise=denoise)
        return samples

    def decode_tiled(self, samples, *, tile_size, overlap):
        images, = self.nodes.VAEDecodeTiled().decode(self.vae, samples,
                                                   tile_size=tile_size, overlap=overlap)
        return images
