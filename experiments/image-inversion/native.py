"""Native full-noise inversion, independent replay and controls via Radiance manager."""
import argparse
import base64
import hashlib
import io
import json
import sys
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from codec import Codec, HERE, ROOT
sys.path.insert(0,str(ROOT/'scripts'))
import manager_client

MODELS = {'krea':('krea2',8), 'qwen':('qwen-image',25)}
CAPTION = 'A portrait of an astronaut in an orange flight suit holding a helmet, with an American flag behind her.'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def packed(x):
    return x.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().astype('<u2').tobytes()


class Study:
    def __init__(self, folder, client, size, steps, deployed_adapters=False, caption=CAPTION):
        self.folder,self.client,self.size,self.steps = folder,client,size,steps
        self.shape = (size//16,size//16,64)
        folder.mkdir(parents=True,exist_ok=True)
        self.caption = caption
        self.worker_builds = {}
        self.adapter_args = {} if deployed_adapters else {"loras": []}
        self.codecs = {k:Codec(k) for k in MODELS}

    def worker_receipt(self,model):
        worker=self.client.worker(MODELS[model][0]) or {}
        pid=worker.get('pid')
        result=dict(pid=pid,state=worker.get('state'))
        if pid:
            exe=Path(f'/proc/{pid}/exe')
            try:
                sig=(pid,exe.stat().st_ino)
                if sig not in self.worker_builds:
                    with exe.open('rb') as handle:
                        self.worker_builds[sig]=hashlib.file_digest(handle,'sha256').hexdigest()
                result['engine_sha256']=self.worker_builds[sig]
            except (FileNotFoundError,PermissionError):
                pass
        return result

    def path(self, stem, suffix):
        return self.folder/(stem+suffix)

    def save(self, stem, rows):
        save_file({'rows':rows.contiguous()},self.path(stem,'.safetensors'))

    def read(self,stem):
        return load_file(self.path(stem,'.safetensors'))['rows']

    def rows_from_seed(self, seed):
        # PyTorch BCHW, then token-major. This is also Qwen's native seed convention.
        return torch.randn(1,64,*self.shape[:2],generator=torch.Generator().manual_seed(seed))[0].permute(1,2,0)

    def generate(self, cfg):
        deadline = time.monotonic() + 300
        while True:
            status, payload = self.client.post('/v1/images/generations', cfg)
            retry = status == 429 or (status == 503 and b'adapter slots are held' in payload)
            if not retry or time.monotonic() >= deadline:
                return status, payload
            time.sleep(3)

    def run(self, model, stem, action, rows, seed=42):
        raw = packed(rows)
        if tuple(rows.shape) != self.shape:
            raise ValueError(f'geometry mismatch in {stem}')
        cfg = dict(model=MODELS[model][0],prompt=self.caption,size=f'{self.size}x{self.size}',
                   steps=self.steps[model],seed=seed,stages=[],n=1,output_format='png',**self.adapter_args)
        meta = dict(config=cfg.copy(),action=action,input_bf16_sha256=sha(raw))
        receipt = self.path(stem,'.json')
        if receipt.exists():
            old = json.loads(receipt.read_text())
            valid = all(old[k]==v for k,v in meta.items())
            valid = valid and old['output_bf16_sha256']==sha(packed(self.read(stem)))
            if action=='replay':
                valid = valid and old['png_sha256']==sha(self.path(stem,'.png').read_bytes())
            if not valid:
                raise RuntimeError(f'configuration or artifact mismatch at {stem}. Use a new folder')
            return
        cfg['experimental_flow'] = dict(direction=action,bf16_le=base64.b64encode(raw).decode())
        start=time.monotonic()
        status,payload = self.generate(cfg)
        if status!=200:
            raise RuntimeError(f'{stem} HTTP {status}: {payload[:500].decode(errors="replace")}')
        result=json.loads(payload)
        reply=result['experimental_flow']
        binary=base64.b64decode(reply['bf16_le'],validate=True)
        z=torch.from_numpy(np.frombuffer(binary,dtype='<u2').copy()).view(torch.bfloat16).reshape(self.shape)
        s=reply['sigmas']
        if tuple(reply['shape'])!=self.shape or not z.isfinite().all() or reply['evaluations']!=self.steps[model]:
            raise ValueError(f'invalid worker result for {stem}')
        descending = action=='replay'
        if len(s)!=self.steps[model]+1 or (s[0],s[-1])!=((1.,0.) if descending else (0.,1.)) or not all(
                (a>b if descending else a<b) for a,b in zip(s,s[1:])):
            raise ValueError(f'unexpected time grid {s}')
        self.save(stem,z)
        if descending:
            original=base64.b64decode(result['data'][0]['b64_json'],validate=True)
            raw_image=Image.open(io.BytesIO(original))
            meta['decoder_size']=list(raw_image.size)
            rgb=raw_image.convert('RGB').resize((self.size,self.size),Image.Resampling.LANCZOS)
            rgb.save(self.path(stem,'.png'))
            meta['png_sha256']=sha(self.path(stem,'.png').read_bytes())
        elif result['data']:
            raise ValueError('inversion returned unexpected generated pixels')
        meta.update(worker_after_response=self.worker_receipt(model),sigmas=s,evaluations=reply['evaluations'],output_bf16_sha256=sha(binary),
                    elapsed_s=time.monotonic()-start)
        receipt.write_text(json.dumps(meta,indent=2)+'\n')
        print(f'{stem}: {meta["elapsed_s"]:.2f}s',flush=True)

    def normal_control(self,model,seed):
        cfg = dict(model=MODELS[model][0],prompt=self.caption,steps=self.steps[model],size=f'{self.size}x{self.size}',
                   seed=seed,stages=[],n=1,output_format='png',**self.adapter_args)
        status,payload=self.generate(cfg)
        if status!=200:
            raise RuntimeError(f'normal generation HTTP {status}')
        image = Image.open(io.BytesIO(base64.b64decode(json.loads(payload)['data'][0]['b64_json'])))
        image.convert('RGB').resize((self.size,self.size),Image.Resampling.LANCZOS).save(self.path(model+'-normal','.png'))

    def execute(self):
        photo=Image.open(HERE/'pilot/astronaut.png').convert('RGB').resize((self.size,self.size),Image.Resampling.LANCZOS)
        photo.save(self.path('photo','.png'))
        for model,seed in [('krea',501),('qwen',502)]:
            known=self.rows_from_seed(seed)
            if model=='krea':
                binary=subprocess.check_output([str(HERE/'.cache/philox'),str(seed),str(np.prod(self.shape))])
                known=torch.from_numpy(np.frombuffer(binary,dtype='<f4').copy()).reshape(self.shape)
            self.save(model+'-known',known.to(torch.bfloat16))
            self.run(model,model+'-generated','replay',known,seed)
            self.normal_control(model,seed)
        sources=['photo','krea-generated','qwen-generated']
        for model,codec in self.codecs.items():
            for src in sources:
                pixels=Image.open(self.path(src,'.png')).convert('RGB')
                clean=codec.encode(pixels)
                self.save(f'{src}-{model}-clean',clean.to(torch.bfloat16))
                ref=codec.decode(clean.to(torch.bfloat16).float()).convert('RGB')
                ref.resize(pixels.size,Image.Resampling.LANCZOS).save(self.path(f'{src}-{model}-codec','.png'))
                self.run(model,f'{src}-{model}-inverse','invert',clean)
                self.run(model,f'{src}-{model}-own','replay',self.read(f'{src}-{model}-inverse'))
        perm=torch.randperm(64,generator=torch.Generator().manual_seed(306))
        shared=self.rows_from_seed(304)
        self.save('shared-gaussian',shared.to(torch.bfloat16))
        for model in MODELS:
            other='qwen' if model=='krea' else 'krea'
            self.run(model,f'{model}-fresh','replay',shared)
            self.run(model,f'{model}-repeat','replay',self.read(f'{model}-known'),901)
            self.run(model,f'{model}-latent-inverse','invert',self.read(f'{model}-generated'))
            for i,src in enumerate(sources):
                wrong=sources[(i+1)%len(sources)]
                cross=self.read(f'{src}-{other}-inverse')
                for arm,z in [('cross',cross),
                              ('wrong',self.read(f'{wrong}-{model}-inverse')),
                              ('cross-wrong',self.read(f'{wrong}-{other}-inverse')),('permuted',cross[...,perm])]:
                    self.run(model,f'{src}-{model}-{arm}','replay',z)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    ap.add_argument('--size',type=int,default=512)
    ap.add_argument('--steps',type=int,help='override both schedules for a solver ablation')
    ap.add_argument('--deployed-adapters', action='store_true', help='use the deployed default LoRA profile')
    ap.add_argument('--comfy',default='/code/ComfyUI')
    manager_client.add_arguments(ap)
    args=ap.parse_args()
    if args.size%16 or args.size<64 or (args.steps is not None and not 1<=args.steps<=100):
        ap.error('invalid canvas or step budget')
    sys.path.insert(0,args.comfy)
    Study(args.folder,manager_client.from_args(args),args.size,{k:args.steps or v[1] for k,v in MODELS.items()},args.deployed_adapters).execute()
