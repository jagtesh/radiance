"""FireRed editing engine with conventional transformer/VAE residency."""
from .diffusion import Diffusion
from ..torch_runtime import fit_reference_tensor


class FireRed(Diffusion):
    def __init__(self, worker, *, model, vae, text_encoder):
        super().__init__(worker)
        stable = self.extension("radiance_firered_stable", "firered_stable_loader.py")
        self.model, self.vae = stable.FireRedStableModelLoader().load(model, vae)
        self.load_clip(text_encoder, family="qwen_image")

    def inference_mode(self):
        import torch
        # Persistent quantized CLIP weights move back from offload between jobs.
        # They need ordinary tensor version counters when rewrapped as Parameters.
        # no_grad avoids recording gradients without creating inference tensors.
        return torch.no_grad()

    def shift_sampling(self, shift):
        from comfy_extras.nodes_model_advanced import ModelSamplingAuraFlow
        self.model, = ModelSamplingAuraFlow().patch_aura(self.model, shift, "flow")

    def normalize_cfg(self, strength):
        from comfy_extras.nodes_cfg import CFGNorm
        self.model = CFGNorm.execute(self.model, strength, pre_cfg=False)[0]

    def scale_reference(self, pixels):
        return fit_reference_tensor(pixels, 1024, 16)

    def encode_edit(self, prompt, pixels):
        import node_helpers
        references = pixels if isinstance(pixels, list) else [pixels]
        if not 1 <= len(references) <= 3:
            raise ValueError("FireRed supports one to three reference images")
        # Match Qwen Edit Plus' text/latent contract while letterboxing each
        # vision/VAE input instead of stretching it to independently rounded axes.
        images_vl = [fit_reference_tensor(image, 384, 1) for image in references]
        ref_latents = [self.vae.encode(fit_reference_tensor(image, 1024, 8)) for image in references]
        template = ("<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), "
                    "then explain how the user's text instruction should alter or modify the image. Generate a new image that meets "
                    "the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n"
                    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n")
        image_prompt = "".join(f"Picture {i+1}: <|vision_start|><|image_pad|><|vision_end|>" for i in range(len(references)))
        tokens = self.clip.tokenize(image_prompt + prompt, images=images_vl, llama_template=template)
        conditioning = self.clip.encode_from_tokens_scheduled(tokens)
        return node_helpers.conditioning_set_values(conditioning, {"reference_latents": ref_latents}, append=True)
