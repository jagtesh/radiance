"""Krea-specific tensor operations. No workflow choices, adapters or API policy."""
from .diffusion import Diffusion
from ..torch_runtime import encode_remote_text


class Krea2(Diffusion):
    def __init__(self, worker, *, model, vae):
        super().__init__(worker)
        self.load_model(model)
        self.load_vae(vae)

    def encode(self, prompt, *, port):
        return encode_remote_text(prompt, port=port, wire=self.wire)

    def enable_identity_edit(self):
        self.edit = self.extension("radiance_krea_edit", "comfyui-krea2edit/__init__.py")

    def grounded_encode(self, prompt, image, *, grounding_px):
        return self.edit.Krea2EditGroundedEncode().encode(self.clip, prompt,
            image=image, grounding_px=grounding_px, system_prompt="")[0]

    def identity_model(self, source, target, pixels, *, ref_boost, ref_boost_a, fit_mode):
        return self.edit.Krea2EditModelPatch().patch(self.model, source,
            ref_boost=ref_boost, ref_boost_a=ref_boost_a, fit_mode=fit_mode,
            vae=self.vae, source_image=pixels, target_latent=target)[0]
