"""Reservation arithmetic. Values are policy limits, never measured consumption."""
import json
import math
from pathlib import Path
import struct

MIB = 1024 ** 2
DTYPE_BYTES = {'F64': 8, 'F32': 4, 'F16': 2, 'BF16': 2, 'I64': 8, 'I32': 4,
               'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1, 'F8_E4M3': 1, 'F8_E5M2': 1}
IDLE_PROFILE = '__budget_idle__'


def idle_config(config):
    """Internal startup stack: no optional or required adapters, never used for inference."""
    from copy import deepcopy
    config = deepcopy(config)
    config['worker']['lora_profiles'][IDLE_PROFILE] = []
    config['worker']['default_lora_profile'] = IDLE_PROFILE
    config['worker']['required_loras'] = []
    return config


def positive(value, name, *, zero=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < (0 if zero else 1):
        raise ValueError(f'{name} must be a finite {"nonnegative" if zero else "positive"} MiB value')
    return value


def tensor_estimate(path, precision='stored', *, file_fallback=False):
    """Comfy's load_torch_file retains stored LoRA dtype. Overrides describe other loaders."""
    path = Path(path)
    try:
        with path.open('rb') as stream:
            length = struct.unpack('<Q', stream.read(8))[0]
            if length > 32 * MIB:
                raise ValueError('invalid safetensors header size')
            header = json.loads(stream.read(length))
        size = 0
        dtypes = set()
        for key, tensor in header.items():
            if key == '__metadata__':
                continue
            dtype = tensor['dtype']
            # This loader retains stored tensors. A configured estimate may widen
            # their allowance but cannot pretend a smaller dtype was loaded.
            itemsize = max(DTYPE_BYTES[dtype], DTYPE_BYTES[dtype if precision == 'stored' else precision])
            shape = tensor['shape']
            if any(type(n) is not int or n < 0 for n in shape):
                raise ValueError('invalid tensor shape')
            size += math.prod(shape) * itemsize
            dtypes.add(dtype)
        if not size:
            raise ValueError('no tensor data')
        return {'bytes': size, 'method': 'tensor-shapes', 'stored_dtypes': sorted(dtypes), 'loaded_precision': precision}
    except (ValueError, KeyError, struct.error):
        if not file_fallback:
            raise ValueError(f'Cannot estimate LoRA tensors: {path}; configure explicit file fallback or override') from None
        return {'bytes': path.stat().st_size, 'method': 'file-size-fallback', 'loaded_precision': 'unknown'}


def reservation(policy, config, profile=None, pixels=None):
    model = config['id']
    if 'image_workflows' not in policy:  # Compatibility for existing explicit-envelope deployments.
        return {'reservation_mib': policy['image_peak_mib'][model], 'method': 'legacy-envelope'}
    workflow = policy['image_workflows'][model]
    tier = None
    if pixels is not None and workflow.get('baseline_by_max_pixels'):
        tiers = sorted(workflow['baseline_by_max_pixels'], key=lambda item: item['max_pixels'])
        tier = next((item for item in tiers if pixels <= item['max_pixels']), None)
        if tier is None:
            raise ValueError('image dimensions exceed measured workload tiers; configure a larger baseline/override')
        workflow = {**workflow, **tier, 'baseline_peak_mib': tier['peak_mib']}
    worker = config.get('worker', {})
    name = worker.get('default_lora_profile') if profile is None else profile
    profiles = worker.get('lora_profiles', {})
    if profiles and name not in profiles:
        raise ValueError(f'Unknown LoRA profile: {name}')
    stack = profiles.get(name, [])
    filenames = {item['filename'] for item in stack}
    stack = [* [item for item in worker.get('required_loras', []) if item['filename'] not in filenames], *stack]
    enabled = [item for item in stack if item['strength'] != 0]
    settings = workflow.get('lora_profiles', {}).get(name, {})
    estimates = []
    if enabled:
        root = Path(workflow.get('lora_directory', str(Path(worker.get('library_path', '/code/ComfyUI')) / 'models/loras'))).resolve()
        for item in enabled:
            path = (root / item['filename']).resolve()
            if not path.is_relative_to(root):
                raise ValueError('LoRA path escapes configured directory')
            estimate = tensor_estimate(path, settings.get('loaded_precision', workflow.get('lora_loaded_precision', 'stored')),
                                      file_fallback=settings.get('allow_file_size_fallback', False))
            estimates.append({'filename': item['filename'], **estimate})
        tensors_mib = sum(item['bytes'] for item in estimates) / MIB
        lora_allowance = tensors_mib + positive(settings.get('extra_headroom_mib', 512), 'LoRA headroom', zero=True)
    else:
        tensors_mib = lora_allowance = 0
    baseline = workflow.get('baseline_peak_mib')
    if baseline is not None and workflow.get('baseline_no_lora') is not True:
        raise ValueError('baseline must explicitly attest baseline_no_lora to avoid double-counting LoRAs')
    headroom = positive(workflow.get('headroom_mib', 1536), 'workflow headroom', zero=True)
    override = settings.get('reservation_mib_override', workflow.get('reservation_mib_override'))
    if baseline is None and override is None:
        raise ValueError(f'{model} has no measured baseline or explicit provisional reservation override')
    calculated = None if baseline is None else positive(baseline, 'baseline peak') + headroom + lora_allowance
    total = positive(override, 'reservation override') if override is not None else calculated
    if calculated is not None and total < calculated:
        raise ValueError('reservation override cannot undercut baseline + headroom + LoRA allowance')
    allocator_cap = math.ceil(total) - 512
    if 'allocator_cap_mib' in workflow:
        allocator_cap = min(allocator_cap, math.ceil(positive(workflow['allocator_cap_mib'], 'allocator cap') + lora_allowance))
    if 'allocator_cap_mib_override' in settings:
        allocator_cap = positive(settings['allocator_cap_mib_override'], 'allocator cap override')
    if allocator_cap > math.ceil(total) - 512:
        raise ValueError('allocator cap exceeds reservation less 512 MiB non-torch margin')
    return {'reservation_mib': math.ceil(total), 'baseline_peak_mib': baseline, 'headroom_mib': headroom,
            'allocator_cap_mib': allocator_cap,
            'workload_max_pixels': tier['max_pixels'] if tier else None,
            'lora_profile': name, 'enabled_loras': [item['filename'] for item in enabled],
            'lora_tensors_mib': tensors_mib, 'lora_allowance_mib': lora_allowance, 'lora_estimates': estimates,
            'calculated_mib': calculated, 'override_mib': override,
            'baseline_status': workflow.get('baseline_status', 'unqualified'),
            'method': 'override' if override is not None else 'baseline-plus-headroom-plus-loras'}
