import sys,json,time,base64,hashlib,fcntl,datetime
from pathlib import Path
sys.path.insert(0,'scripts')
from manager_client import Conf,Client
r=Path('runtime/krea-dual-sampler'); cfg=Conf('radiance.conf');c=Client(cfg.manager_url(),cfg.api_key())
prompts={
'dim_portrait':'An adult woman in a blue cotton shirt sits at a wooden table in a dim room at night. A small shaded table lamp lights one side of her face. The wall behind her is plain dark gray. Natural skin, softly lit shadows, detailed photograph.',
'dark_render':'A stylized 3D character render of an adult woman, waist-up, neutral background, clean materials, and a contemporary high-quality character design presentation, dark environment, gray walls, low light.'}
seeds=[231564,71903]
conditions={'euler':None,'split4':4,'split5':5}
manifest={'prompts':prompts,'seeds':seeds,'conditions':conditions,'steps':8,'width':768,'height':768,
 'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'order':'prompt, seed, condition; no render exclusions or retries'}
(r/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');runs=[]
with open('/tmp/radiance-deploy.lock','a') as dl,open('/tmp/radiance-gpu-experiments.lock','a') as gl:
 fcntl.flock(dl,fcntl.LOCK_EX);fcntl.flock(gl,fcntl.LOCK_EX)
 status,raw=c.control('/manager/restart');assert status==202,(status,raw[:400]);print('Rolling restart requested',flush=True)
 time.sleep(2)
 for _ in range(180):
  state=c.get('/manager/status')
  if not state.get('manager',{}).get('rolling_restart',False):break
  time.sleep(1)
 else:raise RuntimeError('restart timed out')
 # A known production Euler receipt must remain unchanged by the optional kernel inputs.
 original=Path('docs/audits/evidence/2026-11-16/krea-realism-sweep/deployment')
 body=json.loads((original/'krea2.request.json').read_text())
 status,raw=c.post('/v1/images/generations',body);assert status==200,(status,raw[:400])
 response=json.loads(raw);png=base64.b64decode(response['data'][0]['b64_json'])
 parity={'sha256':hashlib.sha256(png).hexdigest(),'matches_prechange':png==(original/'krea2.png').read_bytes()}
 (r/'euler-parity.json').write_text(json.dumps(parity,indent=2)+'\n');print('Euler parity',parity,flush=True);assert parity['matches_prechange']
 for prompt_id,prompt in prompts.items():
  for seed in seeds:
   for name,boundary in conditions.items():
    tag=f'{prompt_id}_{seed}_{name}'
    body=dict(model='krea2',prompt=prompt,seed=seed,width=768,height=768,steps=8,rebalance=False,output_format='png')
    if boundary is not None:body.update(sampler='euler_dpmpp_2m',sampler_switch_step=boundary)
    (r/f'{tag}.request.json').write_text(json.dumps(body,indent=2)+'\n');t=time.monotonic()
    status,raw=c.post('/v1/images/generations',body);assert status==200,(tag,status,raw[:500])
    response=json.loads(raw);png=base64.b64decode(response['data'][0].pop('b64_json'));assert png.startswith(b'\x89PNG')
    (r/f'{tag}.png').write_bytes(png);(r/f'{tag}.response.json').write_text(json.dumps(response,indent=2)+'\n')
    runs.append(dict(tag=tag,prompt_id=prompt_id,seed=seed,condition=name,seconds=time.monotonic()-t,sha256=hashlib.sha256(png).hexdigest()))
    (r/'runs.json').write_text(json.dumps(runs,indent=2)+'\n');print(tag,round(runs[-1]['seconds'],3),flush=True)
 (r/'status.json').write_text(json.dumps(c.get('/manager/status'),indent=2)+'\n')
print('All planned renders completed.',flush=True)
