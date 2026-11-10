"""Library bootstrap and reusable tensor/image helpers; no Comfy serving runtime."""
import base64
import importlib.util
import io
from pathlib import Path
import sys
import urllib.request


def load_module(name, path):
    path = Path(path)
    spec = importlib.util.spec_from_file_location(name, path,
        submodule_search_locations=[str(path.parent)] if path.name == "__init__.py" else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bootstrap(worker):
    """Configure the existing ROCm inference libraries before their first import."""
    library = Path(worker["library_path"]).resolve()
    sys.path.insert(0, str(library))
    import comfy.options
    comfy.options.enable_args_parsing()
    sys.argv = ["pytorch-worker", *worker.get("comfy_args", [])]
    import comfy.cli_args
    from comfy.cli_args import LatentPreviewMethod
    comfy.cli_args.args.preview_method = LatentPreviewMethod.NoPreviews
    memory_runtime = worker.get("comfy_memory_management", False)
    if memory_runtime:
        from comfy.cli_args import enables_dynamic_vram
        if not enables_dynamic_vram():
            raise ValueError("comfy_memory_management conflicts with disabled DynamicVRAM flags")
        import cuda_malloc
        import comfy_aimdo.control
        from .comfy_memory import prepare, activate
        prepare(comfy.cli_args.args, comfy_aimdo.control, cuda_malloc)
    import nodes
    if memory_runtime:
        import comfy.model_management
        import comfy.model_patcher
        import comfy.memory_management
        activate(comfy.cli_args.args, comfy_aimdo.control, comfy.model_management,
                 comfy.model_patcher, comfy.memory_management)
    maximum = worker.get("max_torch_vram_gib")
    if maximum is not None:
        import torch
        import comfy.model_management
        device = comfy.model_management.get_torch_device()
        if device.type != "cuda":
            raise ValueError("max_torch_vram_gib requires a CUDA or ROCm device")
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, maximum * 1024 ** 3 / total), device)
    import folder_paths
    gguf = load_module("radiance_comfy_gguf", library / "custom_nodes/ComfyUI-GGUF/__init__.py")
    wire = load_module("radiance_encoder_wire", library / "custom_nodes/qwen_remote_encoder/wire.py")
    return nodes, folder_paths, gguf, wire


def encode_remote_text(prompt, *, port, wire, timeout=120):
    """Use the existing Mac tensor protocol without loading a local text encoder."""
    payload = wire.pack({"prompt": prompt, "negative_prompt": "", "keep_vision": True,
                         "images": [], "encode_negative": False}, {})
    request = urllib.request.Request(f"http://127.0.0.1:{port}/encode", data=payload,
                                    headers={"Content-Type": "application/octet-stream"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        metadata, tensors = wire.unpack(response.read())
    extra = metadata["positive"]
    for name, tensor in tensors.items():
        if name.startswith("positive.") and name != "positive.cond":
            extra[name[len("positive."):]] = tensor
    return [[tensors["positive.cond"], extra]]


def png_base64(image):
    import numpy as np
    from PIL import Image
    pixels = np.clip(255.0 * image.cpu().numpy(), 0, 255).astype(np.uint8)
    output = io.BytesIO()
    Image.fromarray(pixels).save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def image_tensor(encoded, *, preserve_alpha=False, canvas_size=None):
    """Decode one uploaded image with the same EXIF orientation as LoadImage."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
        if image.width * image.height > 16 * 1024 * 1024:
            raise ValueError("Input image exceeds 16 megapixels")
        image = ImageOps.exif_transpose(image)
        mode = "RGBA" if preserve_alpha and ("A" in image.getbands() or "transparency" in image.info) else "RGB"
        image = image.convert(mode)
        if canvas_size is not None:
            # Keep the source aspect ratio while aligning the first reference to
            # an explicitly requested canvas. Black fills uncovered regions.
            fill = (0, 0, 0, 255) if mode == "RGBA" else (0, 0, 0)
            image = ImageOps.pad(image, canvas_size, method=Image.Resampling.LANCZOS, color=fill)
        pixels = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy(pixels)[None, ...]


def fit_reference_tensor(pixels, resolution, multiple, *, method="area"):
    """Uniformly resize then black-pad a BHWC reference onto the model grid."""
    import math
    import torch.nn.functional as functional
    import comfy.utils
    height, width = pixels.shape[1:3]
    target_width = max(multiple, round(math.sqrt(resolution**2 * width / height) / multiple) * multiple)
    target_height = max(multiple, round(math.sqrt(resolution**2 * height / width) / multiple) * multiple)
    scale = min(target_width / width, target_height / height)
    fitted_width = max(1, min(target_width, round(width * scale)))
    fitted_height = max(1, min(target_height, round(height * scale)))
    channels_first = pixels.movedim(-1, 1)
    if (fitted_width, fitted_height) != (width, height):
        channels_first = comfy.utils.common_upscale(channels_first, fitted_width, fitted_height, method, "disabled")
    left = (target_width - fitted_width) // 2
    top = (target_height - fitted_height) // 2
    return functional.pad(channels_first, (left, target_width-fitted_width-left,
                                          top, target_height-fitted_height-top)).movedim(1, -1)
