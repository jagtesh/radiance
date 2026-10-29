"""Run the released DiffDoctor artifact detector on fixed fixtures, on CPU.

The pixel scores are sigmoid outputs, not calibrated image-level error rates.
This probe preserves the author's 512-square preprocessing and strict weights.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    import cv2
    import numpy as np
    import torch
    from torchvision import transforms
    from transformers import SegformerConfig, SegformerForSemanticSegmentation, SegformerImageProcessor

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    config = SegformerConfig.from_pretrained(str(args.config), local_files_only=True)
    model = SegformerForSemanticSegmentation(config)
    model.decode_head.classifier = torch.nn.Conv2d(config.decoder_hidden_size, 1, kernel_size=1)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    del state
    model.to('cpu').eval()
    processor = SegformerImageProcessor.from_pretrained(str(args.config), local_files_only=True)
    load_s = time.monotonic() - started
    fixtures = Path('build/previewdiff/knowline-probe-01/images')
    cases = [
        ('clean', fixtures / 'hands.png', 'Five digits on each hand; no obvious hand anatomy error',
         {'left_hand': [.04, .34, .36, .78], 'right_hand': [.63, .34, .97, .78]}),
        ('six_digit', fixtures / 'six-digit.png', 'Six digits on image-left hand; five on image-right',
         {'left_hand': [.02, .29, .39, .76], 'right_hand': [.63, .32, .97, .77]}),
        ('preview', fixtures / 'preview.png', 'Intermediate denoised preview; five visible digits on each hand',
         {'left_hand': [.04, .34, .36, .78], 'right_hand': [.63, .34, .97, .78]}),
        ('mug', fixtures / 'mug.png', 'No human body is present; aligned mug control', {}),
    ]
    if args.cases:
        manifest = json.loads(args.cases.read_text())
        cases = [(row['id'], args.cases.parent / row['image'], row['label_source'], {})
                 for row in manifest['cases']]
    receipt = {
        'scope': manifest['scope'] if args.cases else 'Four-image exploratory test; no binary threshold selected from these fixtures',
        'model': 'DiffDoctor artifact detector, SegFormer MiT-B5', 'device': 'cpu',
        'dtype': 'float32', 'threads': 4, 'parameters': sum(p.numel() for p in model.parameters()),
        'load_s': load_s, 'torch_version': torch.__version__, 'opencv_version': cv2.__version__,
        'source_revision': '8332a2207c9d331686c7cb2175a3903cae7db626',
        'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'probe_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'preprocessing': 'OpenCV INTER_LINEAR RGB resize 512x512, ToTensor, author HF processor do_rescale=False',
        'cases': [],
    }

    def stats(values):
        return {**{key: float(np.quantile(values, q)) for key, q in
            [('median', .5), ('p95', .95), ('p99', .99), ('max', 1)]},
            'mean': float(values.mean()), 'fraction_above_0_5': float((values > .5).mean())}

    for name, path, truth, regions in cases:
        image = cv2.imread(str(path))
        assert image is not None, path
        image = cv2.resize(image, (512, 512))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = transforms.ToTensor()(image)
        inputs = processor(tensor, return_tensors='pt', do_rescale=False)['pixel_values']
        # One excluded warm-up followed by two complete CPU forwards.
        times = []
        with torch.inference_mode():
            for repeat in range(3):
                start = time.monotonic()
                pred = model(inputs)
                pred = torch.nn.functional.interpolate(pred.logits, size=inputs.shape[-2:],
                                                       mode='bilinear', align_corners=False)
                scores = pred.sigmoid()[0, 0].numpy()
                elapsed = time.monotonic() - start
                if repeat: times.append(elapsed)
        np.save(args.output / (name + '.scores.npy'), scores)
        cv2.imwrite(str(args.output / (name + '.score-map.png')), (scores * 255).astype(np.uint8))
        region_scores = {}
        for region, (x0, y0, x1, y1) in regions.items():
            region_scores[region] = stats(scores[int(y0*512):int(y1*512), int(x0*512):int(x1*512)])
        record = {'name': name, 'image': str(path), 'image_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                  'ground_truth': truth, 'elapsed_s': times, 'whole_image': stats(scores),
                  'region_boxes_normalized': regions, 'regions': region_scores}
        receipt['cases'].append(record)
        (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
