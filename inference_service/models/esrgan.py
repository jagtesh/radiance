"""ESRGAN tensor upscaling with reusable alpha-aware image operations."""
from ..torch_runtime import bootstrap


class ESRGAN:
    def __init__(self, worker, *, model):
        bootstrap(worker)
        from comfy_extras.nodes_upscale_model import UpscaleModelLoader
        self.model = UpscaleModelLoader.execute(model)[0]

    def inference_mode(self):
        import torch
        return torch.inference_mode()

    def upscale(self, image):
        from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel
        return ImageUpscaleWithModel.execute(self.model, image)[0]
