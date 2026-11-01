"""Krea-specific tensor operations. No workflow choices, adapters or API policy."""
from .diffusion import Diffusion
from ..torch_runtime import encode_remote_text
from ..mac_aux import MacVAE


class Krea2(Diffusion):
    def __init__(self, worker, *, model, vae):
        super().__init__(worker)
        if model.endswith("_quark_mxfp4.safetensors"):
            loader = self.extension("radiance_quark_mxfp4", "quark_mxfp4/__init__.py")
            self.model, = loader.QuarkMXFP4Loader().load_unet(model)
        else:
            self.load_model(model)
        if vae is not None:
            self.vae = MacVAE(self.wire, worker["mac_auxiliary"])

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

    def enable_anygles(self, adapter, *, strength):
        self.anygles = self.extension("radiance_anygles", "krea2-anygles/__init__.py")
        loader = self.anygles.NODE_CLASS_MAPPINGS["Krea2AnyglesLoadLoRA"]()
        self.model, self.projection = loader.load(self.model, adapter, strength)

    def camera_view(self, pixels, *, yaw, elevation, distance, prompt, checkpoint):
        camera = self.anygles.NODE_CLASS_MAPPINGS["Krea2AnyglesNativeCamera"]()
        return camera.prepare(pixels, yaw, elevation, distance, prompt, checkpoint)

    def encode_anygles(self, source, normal, prompt, *, reference_max_edge, vlm_reference):
        encoder = self.anygles.NODE_CLASS_MAPPINGS["Krea2AnyglesEncode"]()
        return encoder.encode(self.clip, self.vae, prompt, source, normal,
                               reference_max_edge, vlm_reference)

    def anygles_model(self, control, *, kv_cache):
        patch = self.anygles.NODE_CLASS_MAPPINGS["Krea2AnyglesModelPatch"]()
        return patch.patch(self.model, control, self.projection, kv_cache)[0]
