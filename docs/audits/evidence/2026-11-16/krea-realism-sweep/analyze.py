import pathlib,json,numpy as np,csv,hashlib
from PIL import Image,ImageFilter,ImageDraw
r=pathlib.Path('runtime/krea-realism-sweep');rows=json.loads((r/'runs.json').read_text());metrics=[]
for row in rows:
 if row['status']!='ok':continue
 p=r/(row['tag']+'.png');im=Image.open(p).convert('RGB');a=np.asarray(im,dtype=float)/255.;y=a@np.array([.2126,.7152,.0722]);linear=np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4);ly=linear@np.array([.2126,.7152,.0722]);hp=(a-np.asarray(im.filter(ImageFilter.GaussianBlur(1)),dtype=float)/255.)@np.array([.2126,.7152,.0722]);m=dict(row,mean_srgb_luma=float(y.mean()),mean_linear_luminance=float(ly.mean()),median_srgb_luma=float(np.median(y)),dark_fraction_lt_0_1=float((y<.1).mean()),highpass_rms=float(np.sqrt((hp**2).mean())),sha256=hashlib.sha256(p.read_bytes()).hexdigest());metrics.append(m)
paired=[]
for p in ['window_portrait','garden_portrait']:
 for seed in [231564,71903,420817,902651]:
  sub={m['strength']:m for m in metrics if m['prompt_id']==p and m['seed']==seed}
  for hi,lo in [(.8,.3),(.8,0.),(.3,0.)]:
   if hi not in sub or lo not in sub:continue
   paired.append({'prompt_id':p,'seed':seed,'comparison':f'{lo}-{hi}',**{f'{k}_delta':sub[lo][k]-sub[hi][k] for k in ['mean_srgb_luma','mean_linear_luminance','highpass_rms']}})
summary={}
for comp in ['0.3-0.8','0.0-0.8','0.0-0.3']:
 v=[p for p in paired if p['comparison']==comp];s={'n':len(v)}
 for k in ['mean_srgb_luma','mean_linear_luminance','highpass_rms']:
  a=np.array([p[k+'_delta'] for p in v]);s[k]={name:float(fn(a)) for name,fn in [('mean',np.mean),('median',np.median),('min',np.min),('max',np.max),('sample_sd',lambda a:np.std(a,ddof=1))]} if len(a) else {};s[k]['positive_count']=int((a>0).sum())
 summary[comp]=s
condition_summary=[]
for prompt in ['all','window_portrait','garden_portrait']:
 for strength in [.8,.3,0.]:
  sub=[m for m in metrics if m['strength']==strength and (prompt=='all' or m['prompt_id']==prompt)]
  if sub:condition_summary.append(dict(prompt_id=prompt,strength=strength,n=len(sub),**{k:float(np.mean([m[k] for m in sub])) for k in ['mean_srgb_luma','mean_linear_luminance','highpass_rms']}))
(r/'condition-summary.json').write_text(json.dumps(condition_summary,indent=2))
for name,obj in [('metrics',metrics),('paired-results',paired),('summary',summary)]: (r/(name+'.json')).write_text(json.dumps(obj,indent=2))
for name,obj in [('metrics',metrics),('paired-results',paired)]:
 if obj:
  with (r/(name+'.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=list(obj[0]));w.writeheader();w.writerows(obj)
for prompt in ['window_portrait','garden_portrait']:
 out=Image.new('RGB',(320*3,350*4),'white');d=ImageDraw.Draw(out)
 for y,seed in enumerate([231564,71903,420817,902651]):
  for x,strength in enumerate([.8,.3,0.]):
   p=r/f'{prompt}_s{seed}_r{strength}.png'
   if p.exists():out.paste(Image.open(p).convert('RGB').resize((320,320)),(x*320,y*350+28))
   d.text((x*320+5,y*350+5),f'seed {seed}, realism {strength}',fill='black')
 out.save(r/(prompt+'-contact.png'))
print(json.dumps(summary,indent=2))
