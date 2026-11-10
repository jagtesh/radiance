"""Mac request contexts: shared immutable weights, private module/cache state."""
import copy


def encoder_context(encoder, mx):
    context = copy.copy(encoder)
    context.tokenizer = copy.deepcopy(encoder.tokenizer)
    # MLX modules are dictionary trees. Arrays from the fully evaluated startup
    # model are immutable shared values; module dictionaries and cache attributes
    # belong to the request. No weights are loaded or quantized here.
    memo = {}
    seen = set()

    def remember(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, mx.array):
            memo[id(value)] = value
        elif isinstance(value, dict):
            for item in value.values():
                remember(item)
            for item in getattr(value, '__dict__', {}).values():
                remember(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                remember(item)

    remember(encoder.model)
    context.model = copy.deepcopy(encoder.model, memo)
    context.language = context.model.language_model
    return context


class ResidentVae:
    """Use the existing Qwen 2-D VAE forward/pre/postprocessing without its
    process-global Comfy load/offload manager in request threads.

    The model is materialized once by startup. Request module objects/caches and
    registered buffers are private; parameter storage is shared read-only.
    """
    def __init__(self, vae):
        if vae.latent_dim != 2 or vae.latent_channels != 64:
            raise ValueError('Resident provider requires the Qwen Image 2.1 2-D VAE')
        self.vae = vae
        vae.first_stage_model.eval().requires_grad_(False)
        vae.first_stage_model.to(device=vae.device, dtype=vae.vae_dtype)

    def request_context(self):
        context = copy.copy(self.vae)
        memo = {id(p): p for p in self.vae.first_stage_model.parameters()}
        context.first_stage_model = copy.deepcopy(self.vae.first_stage_model, memo)
        return context

    def call(self, operation, tensor):
        import torch
        v = self.request_context()
        if operation == 'encode':
            pixels = v.vae_encode_crop_pixels(tensor).movedim(-1, 1)
            do_tile = False
            try:
                output = v.first_stage_model.encode(v.process_input(pixels).to(device=v.device, dtype=v.vae_dtype))
                output = output.to(device=v.output_device, dtype=v.vae_output_dtype())
            except torch.OutOfMemoryError:
                do_tile = True
            if do_tile:
                # Same 2-D fallback as VAE.encode; this entry point does not
                # invoke load_models_gpu or move shared weights.
                output = v.encode_tiled_(pixels)
            if v.format_encoded is not None:
                output = v.format_encoded(output)
            return output
        if operation != 'decode':
            raise ValueError('Unsupported VAE operation')
        if tensor.ndim == 5:
            if tensor.shape[2] != 1:
                raise ValueError('Qwen Image VAE accepts single-frame latents')
            tensor = tensor[:, :, 0]
        if tensor.ndim != 4 or tensor.shape[1] != 64:
            raise ValueError('Expected BCHW 64-channel latent')
        do_tile = False
        try:
            output = v.first_stage_model.decode(tensor.to(device=v.device, dtype=v.vae_dtype))
            output = v.process_output(output.to(device=v.output_device, dtype=v.vae_output_dtype(), copy=True))
        except torch.OutOfMemoryError:
            do_tile = True
        if do_tile:
            output = v.decode_tiled_(tensor)
        return output.movedim(1, -1)
