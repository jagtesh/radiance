"""Reusable PyTorch diffusion operations; workflow choices belong to callers."""
from pathlib import Path

from ..torch_runtime import bootstrap, load_module


class Diffusion:
    def __init__(self, worker):
        self.nodes, self.paths, self.gguf, self.wire = bootstrap(worker)
        self.library = Path(worker["library_path"])

    def load_model(self, filename):
        self.paths.get_full_path_or_raise("diffusion_models", filename)
        if filename.endswith(".gguf"):
            self.model, = self.gguf.NODE_CLASS_MAPPINGS["UnetLoaderGGUF"]().load_unet(filename)
        else:
            self.model, = self.nodes.UNETLoader().load_unet(filename, "default")

    def load_vae(self, filename):
        self.vae, = self.nodes.VAELoader().load_vae(filename)

    def load_clip(self, filename, *, family, device="default"):
        self.clip, = self.nodes.CLIPLoader().load_clip(filename, family, device)

    def extension(self, name, path):
        return load_module(name, self.library / "custom_nodes" / path)

    def apply_lora(self, filename, strength, *, clip_strength=None):
        if clip_strength is None:
            self.model, = self.nodes.LoraLoaderModelOnly().load_lora_model_only(self.model, filename, strength)
        else:
            self.model, self.clip = self.nodes.LoraLoader().load_lora(
                self.model, self.clip, filename, strength, clip_strength)

    def inference_mode(self):
        import torch
        return torch.inference_mode()

    def encode_local(self, prompt):
        conditioning, = self.nodes.CLIPTextEncode().encode(self.clip, prompt)
        return conditioning

    def zero_conditioning(self, conditioning):
        negative, = self.nodes.ConditioningZeroOut().zero_out(conditioning)
        return negative

    def empty_latent(self, width, height):
        latent, = self.nodes.EmptyLatentImage().generate(width, height, 1)
        return latent

    def sd3_latent(self, width, height):
        from comfy_extras.nodes_sd3 import EmptySD3LatentImage
        return EmptySD3LatentImage.execute(width, height, 1)[0]

    def flux_latent(self, width, height):
        from comfy_extras.nodes_flux import EmptyFlux2LatentImage
        return EmptyFlux2LatentImage.execute(width, height, 1)[0]

    def encode_image(self, pixels):
        latent, = self.nodes.VAEEncode().encode(self.vae, pixels)
        return latent

    def sample(self, latent, positive, negative, *, seed, steps, cfg, sampler, scheduler, denoise, model=None):
        samples, = self.nodes.KSampler().sample(self.model if model is None else model, seed, steps, cfg, sampler,
            scheduler, positive, negative, latent, denoise=denoise)
        return samples

    def decode(self, samples):
        images, = self.nodes.VAEDecode().decode(self.vae, samples)
        return images

    def decode_tiled(self, samples, *, tile_size, overlap, temporal_overlap=8):
        images, = self.nodes.VAEDecodeTiled().decode(self.vae, samples,
            tile_size=tile_size, overlap=overlap, temporal_size=64, temporal_overlap=temporal_overlap)
        return images
