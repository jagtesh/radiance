"""MOSS model loading, conditioning and guidance patches."""
from .diffusion import Diffusion
from ..torch_runtime import encode_remote_text


class MossImage(Diffusion):
    def __init__(self, worker, *, model, vae):
        super().__init__(worker)
        moss = self.extension("radiance_moss", "moss-image/__init__.py")
        from radiance_moss.loaders import load_model
        self.model = load_model(self.paths.get_full_path_or_raise("diffusion_models", model), "bf16")
        self.load_vae(vae)

    def encode(self, prompt, *, port):
        return encode_remote_text(prompt, port=port, wire=self.wire)

    def shift_sampling(self, shift):
        from comfy_extras.nodes_model_advanced import ModelSamplingSD3
        self.model, = ModelSamplingSD3().patch(self.model, shift)

    def skip_layer_guidance(self, *, single_layers, double_layers, start, end):
        from comfy_extras.nodes_slg import SkipLayerGuidanceDiTSimple
        self.model = SkipLayerGuidanceDiTSimple.execute(self.model, start, end,
                                                       double_layers, single_layers)[0]
