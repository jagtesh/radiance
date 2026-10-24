"""Inference-only counterpart of the installed ComfyUI main.py memory startup.

Keep initialization before tensor imports, and device activation before loaders.
No graph executor, web server or custom-node discovery is started here.
"""
import logging
import os


def prepare(args, control, allocator):
    os.environ['TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL'] = '1'
    if 'rocm' in allocator.get_torch_version_noimport():
        os.environ['OCL_SET_SVM_SIZE'] = '4194304'
    control.init(
        simple_vram_headroom=None if args.reserve_vram is None else int(args.reserve_vram * 1024 ** 3),
        nvml_pressure=not args.disable_nvml_pressure,
    )


def activate(args, control, management, patcher, memory):
    supported = management.is_nvidia() or (
        management.is_amd() and management.rocm_version >= (7, 14))
    if not args.enable_dynamic_vram and (
        not supported or management.torch_version_numeric < (2, 8)):
        raise RuntimeError('Configured Comfy DynamicVRAM is unsupported by this device/runtime')
    initialized = control.init_devices(
        (device.index, int(args.vram_headroom * 1024 ** 3))
        for device in management.get_all_torch_devices())
    if not initialized:
        raise RuntimeError('Configured Comfy DynamicVRAM failed to initialize')
    control.set_log_info()
    patcher.CoreModelPatcher = patcher.ModelPatcherDynamic
    memory.aimdo_enabled = True
    logging.info('Comfy DynamicVRAM memory management enabled')
