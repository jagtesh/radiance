"""CPU HADM-L EMA probe, using publisher preprocessing and inference settings.

Research-only compatibility: Pillow LINEAR alias; optional unused MMCV imports;
PyTorch SDPA replaces xFormers attention, with a reference-branch parity check.
No model service, training state, CUDA allocation or production config changes.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import resource
import time
import types


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--cases', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--init-only', action='store_true')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--size', type=int, default=1024, choices=(512, 768, 1024))
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--variant', choices=('local', 'global'), default='local')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import sys
    sys.path.insert(0, str(args.source))
    import torch
    from PIL import Image
    Image.LINEAR = Image.BILINEAR
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    from detectron2.config import LazyConfig, instantiate
    from detectron2.modeling.backbone import vit
    from detectron2.engine.defaults import DefaultInferencer
    from detectron2.data.detection_utils import read_image
    from safetensors.torch import load_file

    def attention(q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=0).transpose(1, 2)
    vit.xops = types.SimpleNamespace(memory_efficient_attention=attention)
    torch.manual_seed(1729)
    check = vit.Attention(dim=64, num_heads=4, rope=torch.nn.Identity(), xattn=False).eval()
    sample = torch.randn(2, 8, 8, 64)
    with torch.inference_mode():
        reference = check(sample)
        check.xattn = True
        actual = check(sample)
    parity = float((reference - actual).abs().max())
    assert parity < 1e-5, parity
    del sample, check, reference, actual

    cfg = LazyConfig.load(str(args.source / ('projects/ViTDet/configs/eva2_o365_to_coco/demo_' + args.variant + '.py')))
    cfg.model.backbone.net.use_act_checkpoint = False
    cfg.model.backbone.net.img_size = args.size
    cfg.model.backbone.square_pad = args.size
    start = time.monotonic()
    model = instantiate(cfg.model).cpu().eval()
    receipt = {'model': 'HADM-L' if args.variant == 'local' else 'HADM-G', 'source_revision': 'd09f66758e169a9271efadf6233c7bb912eb1a9e',
        'backend': f'CPU PyTorch float32, {args.threads} threads, SDPA equivalent of xFormers',
        'input_size': args.size,
        'sdpa_vs_publisher_math_max_abs': parity, 'init_s': time.monotonic() - start,
        'parameters': sum(p.numel() for p in model.parameters()), 'rows': []}
    if args.init_only:
        receipt['named_buffers'] = list(dict(model.named_buffers()))
        receipt['state_keys'] = list(model.state_dict())
        (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))
        print(json.dumps({k: v for k, v in receipt.items() if k not in ('named_buffers', 'state_keys')}), flush=True)
        return
    start = time.monotonic()
    weights = load_file(str(args.weights), device='cpu')
    regenerated = []
    if args.size != 1024:
        current = model.state_dict()
        for key in list(weights):
            if '.rope' in key and key.endswith(('.freqs_cos', '.freqs_sin')):
                # These are derived, non-learned position buffers. Keep the
                # source constructor's frequencies for the new input grid.
                weights[key] = current[key]
                regenerated.append(key)
    keys = set(model.state_dict())
    extras = {k: weights.pop(k) for k in list(weights) if k not in keys}
    buffers = dict(model.named_buffers())
    for key, value in extras.items():
        assert key in buffers and buffers[key].shape == value.shape
        buffers[key].copy_(value)
    result = model.load_state_dict(weights, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    del weights, extras
    gc.collect()
    receipt.update({'load_s': time.monotonic() - start,
        'regenerated_position_buffers': regenerated,
        'weights_sha256': hashlib.file_digest(args.weights.open('rb'), 'sha256').hexdigest(),
        'preprocessing': 'publisher DefaultInferencer: BGR, ResizeShortestEdge max1024, source JPEG or PNG transcoded JPEG quality95',
        'classes': (['face', 'torso', 'arm', 'leg', 'hand', 'feet'] if args.variant == 'local' else
                    ['human missing arm', 'human missing face', 'human missing feet', 'human missing hand',
                     'human missing leg', 'human missing torso', 'human with extra arm', 'human with extra face',
                     'human with extra feet', 'human with extra hand', 'human with extra leg', 'human with extra torso'])})
    infer = DefaultInferencer(cfg, model)
    manifest = json.loads(args.cases.read_text())
    receipt['scope'] = manifest['scope']
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))
    cases = manifest['cases'][:args.limit] if args.limit else manifest['cases']
    for case in cases:
        path = args.cases.parent / case['image']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case['sha256']
        if path.suffix.lower() not in ('.jpg', '.jpeg'):
            converted = args.output / (case['id'] + '.jpg')
            with Image.open(path) as image:
                image.convert('RGB').save(converted, quality=95)
            path = converted
        frame = read_image(str(path), format='BGR')
        start = time.monotonic()
        with torch.inference_mode():
            output = infer(frame)['instances'].to('cpu')
        elapsed = time.monotonic() - start
        record = {**case, 'elapsed_s': elapsed, 'boxes': output.pred_boxes.tensor.tolist(),
            'scores': output.scores.tolist(), 'classes': output.pred_classes.tolist(),
            'max_score': float(output.scores.max()) if len(output) else 0,
            'peak_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2}
        receipt['rows'].append(record)
        (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))
        print(json.dumps({k: record[k] for k in ('id', 'expected', 'elapsed_s', 'max_score', 'peak_rss_gib')}), flush=True)
    receipt['complete'] = True
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
