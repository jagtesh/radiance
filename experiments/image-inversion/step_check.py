"""Repeat the photograph round trip at twice each native step budget."""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from codec import HERE, psnr
from native import MODELS, Study, manager_client


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--comfy', default='/code/ComfyUI')
    manager_client.add_arguments(parser)
    args = parser.parse_args()
    sys.path.insert(0, args.comfy)
    os.environ.setdefault('TORCH_HOME', str(HERE / '.cache/torch'))
    sys.path.insert(0, str(HERE / '.cache/metrics'))
    import lpips
    torch.set_num_threads(4)
    measure = lpips.LPIPS(net='squeeze', version='0.1', verbose=False).eval()

    def rgb_tensor(image):
        return torch.from_numpy(np.array(image.convert('RGB'))).permute(2, 0, 1).float()[None] / 127.5 - 1

    photo = Image.open(args.baseline / 'photo.png').convert('RGB')
    budgets = {key: steps * 2 for key, (_, steps) in MODELS.items()}
    study = Study(args.output, manager_client.from_args(args), photo.width, budgets)
    records = []
    for model, steps in budgets.items():
        clean = load_file(args.baseline / f'photo-{model}-clean.safetensors')['rows']
        stem = f'photo-{model}'
        study.run(model, stem + '-inverse', 'invert', clean)
        study.run(model, stem + '-own', 'replay', study.read(stem + '-inverse'))
        image = Image.open(study.path(stem + '-own', '.png')).convert('RGB')
        with torch.inference_mode():
            distance = float(measure(rgb_tensor(photo), rgb_tensor(image)).item())
        records.append(dict(receiver=model, steps_each_way=steps, psnr_to_A=psnr(photo, image),
                            lpips_to_A=distance))

    with (args.output / 'scores.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == '__main__':
    main()
