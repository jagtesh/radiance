"""Explicit, text-only Euler inversion and replay using the upstream denoisers."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from codec import Codec, HERE, ROOT, provider

CAPTION = "A photograph of an astronaut in a white space suit with an American flag in the background."
MODELS = {
    'krea': ('Comfy-Org/Krea-2', '1171f4dc7e325bf3734586942e737872506c73e1',
             'diffusion_models/krea2_turbo_bf16.safetensors', '78bbf8f4165eda19cea3cb06c78089221932a39e2eed8af9da741f942c47ffb3'),
    'qwen': ('Comfy-Org/Qwen-Image-2.1', 'aacf31a6d48e707f352ecba714cee0680da3479b',
             'diffusion_models/qwen_image_2.1_bf16.safetensors', '89f4158d066cc33906a199fca85634f766892dd78f49b6698dabf187ac86c4bc'),
}


def condition(name, caption):
    config = 'krea2-edit' if name == 'krea' else 'qwen'
    adapter = json.loads((ROOT/f'deploy/macpro/{config}-native-adapters.json').read_text())['adapters']['conditioning']
    _, tensors = provider(adapter['origin']+adapter['path'],
                          dict(prompt=caption, negative_prompt='', images=[], keep_vision=True,
                               encode_negative=False), {})
    return tensors['positive.cond'].float().contiguous()


def load_model(name, filename):
    from comfy import ops
    from comfy.ldm.krea2.model import SingleStreamDiT
    from comfy.ldm.qwen_image21.model import QwenImage21Transformer2DModel
    constructor = SingleStreamDiT if name == 'krea' else QwenImage21Transformer2DModel
    model = constructor(device='meta', dtype=torch.float32, operations=ops.manual_cast)
    # Map original weights and cast as needed in each layer. This avoids an extra
    # full model allocation on a machine with limited available RAM.
    with safe_open(filename, framework='pt') as f:
        weights = {key: f.get_tensor(key) for key in f.keys() if key != '__metadata__'}
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval()


def grid(name, steps):
    mu = 1.15 if name == 'krea' else 0.69
    # Euler/simple, full noise to clean, with the receiver's own time shift.
    t = torch.arange(steps, 0, -1, dtype=torch.float64)/steps
    if name == 'qwen':
        t = (10000 - torch.floor(torch.arange(steps,dtype=torch.float64)*10000/steps))/10000
    shifted = math.exp(mu)*t / (1+(math.exp(mu)-1)*t)
    return shifted.float().tolist()+[0.0]


def velocity(model, name, rows, sigma, context):
    single = rows.ndim == 3
    rows = rows.unsqueeze(0) if single else rows
    b,h,w,c = rows.shape
    if name == 'krea':
        x = rows.reshape(b,h,w,16,2,2).permute(0,3,1,4,2,5).reshape(b,16,h*2,w*2)
    else:
        x = rows.permute(0,3,1,2)
    v = model(x.contiguous(), torch.full((b,),sigma,dtype=torch.float32),
              context.expand(b,-1,-1).contiguous())
    if name == 'krea':
        out = v.reshape(b,16,h,2,w,2).permute(0,2,4,1,3,5).reshape(b,h,w,c)
    else:
        out = v.permute(0,2,3,1)
    return out[0] if single else out


def integrate(model,name,inputs,sigmas,context):
    rows = inputs.float()
    elapsed = []
    for index,(s,t) in enumerate(zip(sigmas,sigmas[1:])):
        start = time.monotonic()
        rows = rows + (t-s)*velocity(model,name,rows,s,context)
        if not rows.isfinite().all():
            raise ValueError(f'nonfinite state at step {index}')
        elapsed.append(time.monotonic()-start)
        print(f'{name} {s:.4f} -> {t:.4f} ({elapsed[-1]:.2f}s)', flush=True)
    return rows, elapsed


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['condition','invert','replay','noise'])
    ap.add_argument('model', choices=MODELS)
    ap.add_argument('output', type=Path)
    ap.add_argument('--source', type=Path, help='safetensors containing the starting tensor')
    ap.add_argument('--key', default='rows')
    ap.add_argument('--context', type=Path)
    ap.add_argument('--caption', default=CAPTION)
    ap.add_argument('--steps', type=int)
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--seed', type=int, default=304)
    ap.add_argument('--comfy', default='/code/ComfyUI')
    ap.add_argument('--threads', type=int, default=12)
    ap.add_argument('--weights', type=Path)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0, args.comfy)
    torch.set_num_threads(args.threads)
    if args.action == 'condition':
        save_file({'context': condition(args.model,args.caption)},args.output,metadata={'caption':args.caption,'model':args.model})
        return
    if args.action == 'noise':
        if args.size % 16 or args.size < 16:
            ap.error('size must be a positive multiple of 16')
        gen = torch.Generator().manual_seed(args.seed)
        save_file({'rows':torch.randn(args.size//16,args.size//16,64,generator=gen)},args.output,metadata={'seed':str(args.seed)})
        return
    if not args.source or not args.context:
        ap.error('invert and replay require --source and --context')
    from comfy.cli_args import args as comfy_args
    comfy_args.cpu = True
    rows = load_file(args.source)[args.key].float()
    with safe_open(args.context,framework='pt') as f:
        if f.metadata()['model'] != args.model:
            ap.error('conditioning model mismatch')
        context = f.get_tensor('context')
        caption = f.metadata()['caption']
    steps = args.steps or (8 if args.model == 'krea' else 25)
    if not 1 <= steps <= 200 or rows.ndim != 3 or rows.shape[-1] != 64:
        ap.error('invalid steps or latent geometry')
    if not rows.isfinite().all() or not context.isfinite().all():
        ap.error('nonfinite input')
    sigmas = grid(args.model, steps)
    if args.action == 'invert':
        sigmas.reverse()
    model = load_model(args.model,args.weights or HERE/'.cache'/f'{args.model}.safetensors')
    rows,elapsed = integrate(model,args.model,rows,sigmas,context)
    save_file({'rows':rows.contiguous()},args.output)
    receipt = dict(model=args.model,action=args.action,sigmas=sigmas,step_seconds=elapsed,
                   source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                   context_sha256=hashlib.sha256(args.context.read_bytes()).hexdigest(),caption=caption,
                   source_key=args.key,shape=list(rows.shape),torch_version=torch.__version__,
                   output_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())
    if args.action == 'replay':
        raw = Codec(args.model).decode(rows)
        from PIL import Image
        im = raw.convert('RGB').resize((rows.shape[1]*16,rows.shape[0]*16), Image.Resampling.LANCZOS)
        im.save(args.output.with_suffix('.png'))
    args.output.with_suffix('.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__ == '__main__':
    main()
