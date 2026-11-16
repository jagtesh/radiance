import sys,json,time,hashlib,fcntl
from pathlib import Path
sys.path.insert(0,'scripts')
from manager_client import Conf,Client
r=Path('runtime/krea-dual-sampler');cfg=Conf('radiance.conf');c=Client(cfg.manager_url(),cfg.api_key())
def call(name,args):
 status,raw=c.post('/mcp',{'jsonrpc':'2.0','id':1,'method':'tools/call','params':{'name':name,'arguments':args}})
 assert status==200,(status,raw[:300])
 d=json.loads(raw);assert not d.get('error'),d.get('error')
 return d['result']['structuredContent']
with open('/tmp/radiance-deploy.lock','a') as dl,open('/tmp/radiance-gpu-experiments.lock','a') as gl:
 fcntl.flock(dl,fcntl.LOCK_EX);fcntl.flock(gl,fcntl.LOCK_EX)
 status,raw=c.control('/manager/reload');assert status==200,(status,raw[:300])
 status,raw=c.control('/manager/restart');assert status==202
 time.sleep(2)
 for _ in range(180):
  state=c.get('/manager/status')
  if not state.get('manager',{}).get('rolling_restart',False):break
  time.sleep(1)
 else:raise RuntimeError('restart did not finish')
 status,raw=c.post('/mcp',{'jsonrpc':'2.0','id':1,'method':'tools/list','params':{}})
 assert status==200 and b'krea2-dual' in raw and b'DPM++' in raw
 (r/'mcp-tools.json').write_bytes(raw)
 m=json.loads((r/'manifest.json').read_text())
 state=call('generate_image',dict(model='krea2-dual',prompt=m['prompts']['dim_portrait'],seed=231564,steps=8,resolution='768x768'))
 for _ in range(60):
  if state['status']!='pending':break
  time.sleep(1);state=call('get_generation',{'generation_id':state['generation_id']})
 assert state['status']=='completed',state
 reference=state['result']['images'][0]['image']
 status,png=c.request('GET','/mcp/media/'+reference);assert status==200
 (r/'mcp-result.json').write_text(json.dumps(state,indent=2)+'\n')
 (r/'mcp-dual.png').write_bytes(png)
 parity={'sha256':hashlib.sha256(png).hexdigest(),'matches_native_split4':png==(r/'dim_portrait_231564_split4.png').read_bytes()}
 (r/'mcp-parity.json').write_text(json.dumps(parity,indent=2)+'\n');print(parity,flush=True)
 assert parity['matches_native_split4']
 (r/'final-status.json').write_text(json.dumps(c.get('/manager/status'),indent=2)+'\n')
