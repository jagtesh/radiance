from pathlib import Path
from PIL import Image,ImageDraw
import json,statistics
r=Path('runtime/krea-dual-sampler'); runs=json.loads((r/'runs.json').read_text());conditions=['euler','split4','split5']
rows=sorted(set((x['prompt_id'],x['seed']) for x in runs))
canvas=Image.new('RGB',(768*3, (768+40)*len(rows)), 'white');draw=ImageDraw.Draw(canvas)
crops=Image.new('RGB',(512*3,(512+40)*len(rows)),'white');cd=ImageDraw.Draw(crops)
for i,(prompt,seed) in enumerate(rows):
 for j,condition in enumerate(conditions):
  im=Image.open(r/f'{prompt}_{seed}_{condition}.png').convert('RGB')
  x=j*768;y=i*808;canvas.paste(im,(x,y+40));draw.text((x+10,y+10),f'{prompt} seed {seed} | {condition}',fill='black')
  # Fixed dark wall crop. This is illustrative, not a noise estimator; scene contents may differ.
  crop=im.crop((576,192,768,384)).resize((512,512),Image.Resampling.LANCZOS)
  crops.paste(crop,(j*512,i*552+40));cd.text((j*512+10,i*552+10),f'{prompt} {seed} | {condition}',fill='black')
canvas.save(r/'comparison.png');crops.save(r/'wall-crops.png')
summary={c:{'n':len([x for x in runs if x['condition']==c]),'mean_http_seconds':statistics.mean(x['seconds'] for x in runs if x['condition']==c)} for c in conditions}
(r/'timings.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
