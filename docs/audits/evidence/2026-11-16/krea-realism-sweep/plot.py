import json,pathlib
from PIL import Image,ImageDraw,ImageFont
r=pathlib.Path('runtime/krea-realism-sweep');m=json.loads((r/'metrics.json').read_text());s=json.loads((r/'summary.json').read_text());im=Image.new('RGB',(1450,820),'white');d=ImageDraw.Draw(im)
f='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';font=ImageFont.truetype(f,19);small=ImageFont.truetype(f,15);title=ImageFont.truetype(f,25)
d.text((35,20),'Krea 2: paired brightness across realism strengths',font=title,fill='black')
d.text((35,62),'2 daylight prompts x 4 seeds | 768 x 768 | 8 steps | model-owned flow-matching Euler schedule',font=font,fill='black');d.text((35,92),'Style 1.3 + Identity V2 1 fixed; same base, VAE and cached-delta execution route',font=small,fill='#333333')
x0,y0,w,h=90,155,650,450
for j in range(6):
 y=y0+h-j*h/5;v=.30+j*.07;d.line((x0,y,x0+w,y),fill='#dddddd');d.text((30,y-9),f'{v:.2f}',font=small,fill='black')
xs=[x0+65,x0+w/2,x0+w-65]
colors=['#1462a3','#cd5839','#319054','#8d59a9','#ca8f12','#1a8c94','#c34c8e','#646464']
for i,(p,seed) in enumerate((p,seed) for p in ['window_portrait','garden_portrait'] for seed in [231564,71903,420817,902651]):
 sub={x['strength']:x for x in m if x['prompt_id']==p and x['seed']==seed};pts=[(xs[j],y0+h-(sub[v]['mean_srgb_luma']-.30)/.35*h) for j,v in enumerate([.8,.3,0.])];d.line(pts,fill=colors[i],width=3)
 for x,y in pts:d.ellipse((x-5,y-5,x+5,y+5),fill=colors[i])
 d.text((95+(i%4)*165,675+(i//4)*28),f'{p.split("_")[0]} {seed}',font=small,fill=colors[i])
for x,label in zip(xs,['0.8','0.3','Off']):d.text((x-15,625),label,font=font,fill='black')
d.text((90,128),'Mean sRGB luma (0-1)',font=small,fill='black')
d.text((840,160),'Paired brightness deltas',font=title,fill='black')
for i,(comp,label) in enumerate([('0.3-0.8','0.3 minus 0.8'),('0.0-0.8','Off minus 0.8'),('0.0-0.3','Off minus 0.3')]):
 v=s[comp]['mean_srgb_luma'];y=220+i*140;d.text((840,y),label,font=font,fill='black');d.text((840,y+32),f"Mean {v['mean']:+.4f} | median {v['median']:+.4f}",font=font,fill='#1462a3');d.text((840,y+61),f"Range {v['min']:+.4f} to {v['max']:+.4f}",font=small,fill='black');d.text((840,y+88),f"{v['positive_count']}/8 brighter | paired SD {v['sample_sd']:.4f}",font=small,fill='black')
d.text((35,765),'Whole-image brightness includes composition changes. Two prompts do not establish universal image-quality parity.',font=small,fill='#444444');im.save(r/'paired-brightness.png')
