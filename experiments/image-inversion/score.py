"""Score full native runs and build a contact sheet with all controls."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors.torch import load_file

from codec import HERE, psnr

NAMES = ['photo','krea-generated','qwen-generated']


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    f=ap.parse_args().folder
    os.environ.setdefault('TORCH_HOME',str(HERE/'.cache/torch'))
    sys.path.insert(0,str(HERE/'.cache/metrics'))
    import lpips
    torch.set_num_threads(4)
    net=lpips.LPIPS(net='squeeze',version='0.1',verbose=False).eval()

    def img(stem):
        return Image.open(f/(stem+'.png')).convert('RGB')

    def tensor(im):
        return torch.from_numpy(np.array(im)).permute(2,0,1).float()[None]/127.5-1

    def latent(stem):
        return load_file(f/(stem+'.safetensors'))['rows'].float().flatten()

    def relative_error(actual,expected):
        return float((actual-expected).norm()/expected.norm())

    def distance(a,b):
        with torch.inference_mode():
            return float(net(tensor(a),tensor(b)).item())

    records=[]
    control={}
    side=160
    title=24
    columns=['Input','Codec','Own inversion','Cross inversion','Fresh noise','Wrong image','Cross, wrong image','Permuted cross']
    sheet=Image.new('RGB',(side*len(columns), (side+title)*6+title),'#ffffff')
    draw=ImageDraw.Draw(sheet)
    for i,col in enumerate(columns):
        draw.text((side*i+4,5),col,fill='black')
    for index,src in enumerate(NAMES):
        image=img(src)
        for j,name in enumerate(['krea','qwen']):
            other='krea' if name=='qwen' else 'qwen'
            codec=img(f'{src}-{name}-codec')
            stems=[src,f'{src}-{name}-codec',f'{src}-{name}-own',f'{src}-{name}-cross',
                   f'{name}-fresh',f'{src}-{name}-wrong',f'{src}-{name}-cross-wrong',f'{src}-{name}-permuted']
            clean=latent(f'{src}-{name}-clean')
            yy=title+(index*2+j)*(title+side)
            draw.text((4,yy+4),f'{src} / {name}',fill='black')
            for idx,stem in enumerate(stems):
                out=img(stem)
                sheet.paste(out.resize((side,side),Image.Resampling.LANCZOS),(idx*side,yy+title))
                if idx==0:
                    continue
                records.append(dict(source=src,receiver=name,arm=columns[idx],psnr_to_A=psnr(image,out),
                                    lpips_to_A=distance(image,out),psnr_to_codec=psnr(codec,out),
                                    lpips_to_codec=distance(codec,out),
                                    relative_clean_error='' if idx==1 else relative_error(latent(stem),clean)))
            if j==0:
                left=latent(f'{src}-{name}-inverse')
                matched=latent(f'{src}-{other}-inverse')
                wrong=latent(f'{NAMES[(index+1)%3]}-{other}-inverse')
                control[src+'-cosines']={k:float(torch.nn.functional.cosine_similarity(left,x,dim=0))
                                         for k,x in [('same_image',matched),('wrong_image',wrong)]}
    for name in ['krea','qwen']:
        known=latent(name+'-known')
        control[name]=dict(known_noise_rel_l2_from_pixels=relative_error(latent(f'{name}-generated-{name}-inverse'),known),
                           known_noise_rel_l2_from_clean=relative_error(latent(name+'-latent-inverse'),known),
                           repeat_final_latent_rel_l2=relative_error(latent(name+'-repeat'),latent(name+'-generated')),
                           repeat_rgb_psnr=psnr(img(name+'-repeat'),img(name+'-generated')))
        control[name]['normal_seed_parity_psnr']=psnr(img(name+'-normal'),img(name+'-generated'))
    sheet.save(f/'comparison.png')
    # The primary question at a scale that preserves the face and background detail.
    panel = 384
    triptych = Image.new('RGB', (3 * panel, panel + 38), 'white')
    labels = ImageDraw.Draw(triptych)
    font = ImageFont.load_default(size=18)
    for i, (stem, label) in enumerate([('photo', 'A   Original photograph'),
                                       ('photo-krea-own', 'A1   Krea 2 Turbo'),
                                       ('photo-qwen-own', 'A2   Qwen-Image-2.1')]):
        labels.text((i * panel + 8, 8), label, fill='black', font=font)
        triptych.paste(img(stem).resize((panel, panel), Image.Resampling.LANCZOS), (i * panel, 38))
    triptych.save(f/'photo-round-trip.png')
    with (f/'scores.csv').open('w') as fp:
        w=csv.DictWriter(fp,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
    (f/'controls.json').write_text(json.dumps(control,indent=2)+'\n')
    print(json.dumps(control,indent=2))


if __name__=='__main__':
    main()
