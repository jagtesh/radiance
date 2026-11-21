"""Run the codec controls through the configured Radiance VAE providers."""
import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load, save, save_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def provider(endpoint, metadata, tensors):
    header = json.dumps(metadata).encode()
    data = struct.pack('<Q', len(header)) + header + save(tensors)
    req = Request(endpoint, data, {'Content-Type': 'application/octet-stream'})
    with urlopen(req, timeout=300) as res:
        reply = res.read()
    size, = struct.unpack('<Q', reply[:8])
    return json.loads(reply[8:8+size]), load(reply[8+size:])


class Codec:
    def __init__(self, name):
        self.name = name
        adapter = 'krea2-edit' if name == 'krea' else 'qwen'
        config = json.loads((ROOT / f'deploy/macpro/{adapter}-native-adapters.json').read_text())
        vae = config['adapters']['vae']
        self.endpoint = vae['origin'] + vae['path']
        self.sha = vae['expected_sha256']
        from comfy.latent_formats import Wan21, QwenImage21
        self.fmt = Wan21() if name == 'krea' else QwenImage21()

    def call(self, op, x):
        meta, tensors = provider(self.endpoint, dict(operation=op, options={}, expected_vae_sha256=self.sha),
                                 {'input': x.contiguous()})
        if meta['vae_sha256'] != self.sha or meta['operation'] != op:
            raise ValueError('VAE identity or operation mismatch')
        out = tensors['output'].float()
        if not out.isfinite().all():
            raise ValueError('nonfinite VAE result')
        return out

    def encode(self, pixels):
        mode = 'RGB' if self.name == 'krea' else 'RGBA'
        x = torch.from_numpy(np.array(pixels.convert(mode))).float()[None] / 255
        z = self.call('encode', x)
        if self.name == 'qwen':
            if z.ndim == 5 and z.shape[2] == 1:
                z = z.squeeze(2)
            if z.ndim != 4 or z.shape[:2] != (1,64):
                raise ValueError(f'unexpected Qwen latent {z.shape}')
            return self.fmt.process_in(z)[0].permute(1,2,0)
        if z.ndim == 4:
            z = z.unsqueeze(2)
        z = self.fmt.process_in(z)
        b, c, frames, h, w = z.shape
        if b != 1 or frames != 1:
            raise ValueError(f'unexpected VAE shape {z.shape}')
        if c != 16:
            raise ValueError(f'unexpected Krea latent {z.shape}')
        return z.reshape(c,h//2,2,w//2,2).permute(1,3,0,2,4).reshape(h//2,w//2,64)

    def decode(self, rows):
        h, w, c = rows.shape
        if self.name == 'krea':
            z = rows.reshape(h,w,16,2,2).permute(2,0,3,1,4).reshape(1,16,1,h*2,w*2)
        else:
            z = rows.permute(2,0,1).reshape(1,c,h,w)
        x = self.call('decode', self.fmt.process_out(z))
        raw = Image.fromarray((x[0].clamp(0,1)*255).round().byte().numpy())
        return raw


def psnr(a,b):
    if a.size != b.size:
        raise ValueError('metric canvas mismatch')
    diff = np.asarray(a.convert('RGB'), dtype=float) - np.asarray(b.convert('RGB'), dtype=float)
    mse = float(np.square(diff).mean())
    return 10 * math.log10(255**2/mse) if mse else 'identical'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('image', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--comfy', default='/code/ComfyUI')
    args = ap.parse_args()
    sys.path.insert(0, args.comfy)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    a = Image.open(args.image).convert('RGB')
    if a.width % 16 or a.height % 16:
        raise ValueError('use an input with both sides divisible by 16')
    codecs = {name: Codec(name) for name in ('krea','qwen')}
    rows = {name: codec.encode(a).contiguous() for name,codec in codecs.items()}
    assert rows['krea'].shape == rows['qwen'].shape == (a.height//16,a.width//16,64)
    save_file(rows, out/'clean.safetensors')
    records = {}
    for src, z in rows.items():
        for dst, codec in codecs.items():
            raw = codec.decode(z)
            if raw.size not in (a.size,(a.width*2,a.height*2)):
                raise ValueError(f'unexpected decode size {raw.size}')
            im = raw.convert('RGB').resize(a.size, Image.Resampling.LANCZOS)
            name = f'{src}-to-{dst}'
            im.save(out/f'{name}.png')
            records[name] = dict(psnr_db=psnr(a,im),raw_size=raw.size,raw_mode=raw.mode)
    receipt = dict(input_sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(),size=a.size,
                   vae_sha256={k:v.sha for k,v in codecs.items()}, shape=list(rows['krea'].shape),
                   domain='normalized clean VAE tokens',results=records)
    (out/'codec.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    main()
