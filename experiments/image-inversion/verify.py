"""Check that the archived tensors and images implement the reported assignments."""
import argparse
import csv
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from native import MODELS, packed, sha


def verify(folder):
    def tensor(stem):
        return load_file(folder / (stem + '.safetensors'))['rows']

    def digest(stem):
        return sha(packed(tensor(stem)))

    def receipt(stem):
        return json.loads((folder / (stem + '.json')).read_text())

    build = (receipt('rollout')['engine_sha256'] if (folder / 'rollout.json').exists()
             else receipt('krea-generated')['worker_after_response'].get('engine_sha256'))
    if not build:
        raise ValueError('no worker binary hash available; verify from the serving host')
    checks = {}
    sources = ['photo', 'krea-generated', 'qwen-generated']
    perm = torch.randperm(64, generator=torch.Generator().manual_seed(306))
    for model in MODELS:
        other = 'qwen' if model == 'krea' else 'krea'
        checks[model + '-generated'] = digest(model + '-known')
        checks[model + '-repeat'] = digest(model + '-known')
        checks[model + '-fresh'] = digest('shared-gaussian')
        checks[model + '-latent-inverse'] = digest(model + '-generated')
        for i, source in enumerate(sources):
            wrong = sources[(i+1) % len(sources)]
            prefix = source + '-' + model + '-'
            cross = source + '-' + other + '-inverse'
            checks[prefix + 'inverse'] = digest(prefix + 'clean')
            checks[prefix + 'own'] = digest(prefix + 'inverse')
            checks[prefix + 'wrong'] = digest(wrong + '-' + model + '-inverse')
            checks[prefix + 'cross'] = digest(cross)
            checks[prefix + 'cross-wrong'] = digest(wrong + '-' + other + '-inverse')
            checks[prefix + 'permuted'] = sha(packed(tensor(cross)[...,perm]))
    for stem, expected_input in checks.items():
        r = receipt(stem)
        output = digest(stem)
        if r['input_bf16_sha256'] != expected_input or r['output_bf16_sha256'] != output:
            raise ValueError(f'tensor checksum mismatch for {stem}')
        if r['worker_after_response'].get('engine_sha256') != build:
            raise ValueError(f'worker binary mismatch for {stem}')
        if r['action'] == 'replay' and sha((folder / (stem + '.png')).read_bytes()) != r['png_sha256']:
            raise ValueError(f'image checksum mismatch for {stem}')
    with (folder / 'scores.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    if len({(r['source'], r['receiver'], r['arm']) for r in rows}) != 42 or len(rows) != 42:
        raise ValueError('expected seven scored arms for each of three sources and two receivers')
    print(f'{folder}: {len(checks)} verified native requests, {len(rows)} scored comparisons, engine {build}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    verify(ap.parse_args().folder)
