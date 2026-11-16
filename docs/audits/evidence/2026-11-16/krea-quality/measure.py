from PIL import Image,ImageDraw,ImageFilter
import numpy as np,pathlib,json,hashlib
root=pathlib.Path('runtime/krea-quality-investigation');metrics={}
order=['base','style_only','realism_only','identity_v2','style_realism','style_identity','realism_identity','default','base_balanced','default_repeat','default_reversed','base_after_stack','exact_base','exact_default','exact_style_realism']
ps=[root/(n+'.png') for n in order if (root/(n+'.png')).exists()]
out=Image.new('RGB',(384*4,420*((len(ps)+3)//4)),'white');d=ImageDraw.Draw(out)
for i,p in enumerate(ps):
 im=Image.open(p).convert('RGB');a=np.asarray(im,dtype=float)/255;y=a@np.array([.2126,.7152,.0722]);blur=np.asarray(im.filter(ImageFilter.GaussianBlur(1)),dtype=float)/255;hp=(a-blur)@np.array([.2126,.7152,.0722]);
 metrics[p.stem]={'mean_luma_srgb':float(y.mean()),'median_luma_srgb':float(np.median(y)),'p10_luma_srgb':float(np.quantile(y,.1)),'dark_fraction_luma_lt_0_1':float((y<.1).mean()),'highpass_rms':float(np.sqrt((hp**2).mean())),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
 x=(i%4)*384;z=(i//4)*420;out.paste(im.resize((384,384)),(x,z+30));d.text((x+5,z+5),p.stem,fill='black')
out.save(root/'contact.png');(root/'metrics.json').write_text(json.dumps(metrics,indent=2))
for n,m in metrics.items():print(n,*(f'{m[k]:.4f}' for k in ['mean_luma_srgb','median_luma_srgb','dark_fraction_luma_lt_0_1','highpass_rms']))
