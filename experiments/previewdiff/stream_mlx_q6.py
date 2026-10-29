"""Research conversion: one pinned HF shard at a time, Q6 text/BF16 vision.

Original downloads created by this run are removed after hash verification and
conversion. No shared HF cache, existing package, or serving config is changed.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import mlx.core as mx
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi().model_info(args.repo, revision=args.revision, files_metadata=True)
    original = args.output / 'source'
    original.mkdir()
    receipt = {'repo': args.repo, 'revision': info.sha, 'bits': 6, 'group_size': 64,
               'mode': 'affine', 'vision': 'source precision', 'shards': [], 'matrix_checks': []}
    for file in info.siblings:
        name = file.rfilename
        if name.endswith('.safetensors') or name.startswith('.') or '/' in name:
            continue
        if Path(name).suffix not in ('.json', '.txt', '.jinja', '.md'):
            continue
        local = Path(hf_hub_download(args.repo, name, revision=info.sha, local_dir=original))
        if name != 'model.safetensors.index.json':
            shutil.copy2(local, args.output / name)
    config = json.loads((args.output / 'config.json').read_text())
    config['quantization'] = {'group_size': 64, 'bits': 6, 'mode': 'affine'}
    config['quantization_config'] = config['quantization']
    (args.output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    weight_map = {}
    start = time.monotonic()
    for file in info.siblings:
        if not file.rfilename.endswith('.safetensors'):
            continue
        assert shutil.disk_usage(args.output).free > file.size + 2 * 1024**3, 'Insufficient disk margin'
        source = Path(hf_hub_download(args.repo, file.rfilename, revision=info.sha, local_dir=original))
        with source.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert digest == file.lfs.sha256, file.rfilename
        raw = mx.load(str(source))
        converted = {}
        quantized = 0
        for key, value in raw.items():
            is_vision = '.visual.' in '.' + key or key.startswith(('vision_', 'vision_model.'))
            if key.endswith('.weight') and value.ndim == 2 and value.shape[-1] % 64 == 0 and not is_vision:
                packed, scales, biases = mx.quantize(value, group_size=64, bits=6, mode='affine')
                converted[key] = packed
                converted[key[:-6] + 'scales'] = scales
                converted[key[:-6] + 'biases'] = biases
                quantized += 1
                if any(part in key for part in ('layers.0.', 'layers.14.', 'layers.27.', 'embed_tokens', 'lm_head')):
                    sample = value[:4].astype(mx.float32)
                    restored = mx.dequantize(packed[:4], scales[:4], biases[:4], group_size=64, bits=6)
                    error = restored.astype(mx.float32) - sample
                    relative = float(mx.sqrt(mx.mean(error * error) / mx.maximum(mx.mean(sample * sample), 1e-20)).item())
                    receipt['matrix_checks'].append({'name': key, 'relative_rmse_first_four_rows': relative})
            else:
                converted[key] = value
        mx.eval(converted)
        destination = args.output / file.rfilename
        mx.save_safetensors(str(destination), converted, metadata={'format': 'mlx'})
        for key in converted:
            weight_map[key] = destination.name
        receipt['shards'].append({'source': file.rfilename, 'source_sha256': digest,
            'source_bytes': source.stat().st_size, 'output_bytes': destination.stat().st_size,
            'quantized_matrices': quantized})
        # Drop mappings and graphs before removing only this run's download.
        del raw, converted, value, packed, scales, biases
        gc.collect()
        mx.clear_cache()
        source.unlink()
        (args.output / 'conversion.json').write_text(json.dumps(receipt, indent=2) + '\n')
        print(json.dumps(receipt['shards'][-1]), flush=True)
    (args.output / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}, indent=2) + '\n')
    receipt['elapsed_s'] = time.monotonic() - start
    receipt['complete'] = True
    (args.output / 'conversion.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'complete': True, 'output': str(args.output), 'elapsed_s': receipt['elapsed_s']}), flush=True)


if __name__ == '__main__':
    main()
