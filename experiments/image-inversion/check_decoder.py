"""Compare the independent codec control and the serving decoder on the same clean tensor."""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image
from safetensors.torch import load_file

from codec import Codec, psnr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--comfy', default='/code/ComfyUI')
    args = parser.parse_args()
    sys.path.insert(0, args.comfy)
    scores = {}
    for model in ('krea', 'qwen'):
        stem = args.folder / (model + '-generated')
        rows = load_file(stem.with_suffix('.safetensors'))['rows'].float()
        external = Codec(model).decode(rows)
        with Image.open(stem.with_suffix('.png')) as served:
            resized = external.convert('RGB').resize(served.size, Image.Resampling.LANCZOS)
            scores[model] = {
                'external_decode_size': list(external.size),
                'served_png_comparison_size': list(served.size),
                'rgb_psnr_between_decoders': psnr(resized, served),
            }
    (args.folder / 'decoder-check.json').write_text(json.dumps(scores, indent=2) + '\n')
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
