import sys,json,time,base64,hashlib,fcntl
from pathlib import Path
sys.path.insert(0,'scripts')
from manager_client import Conf,Client
root=Path('runtime/krea-realism-sweep'); out=root/'deployment'
cfg=Conf('radiance.conf'); c=Client(cfg.manager_url(),cfg.api_key())
with open('/tmp/radiance-deploy.lock','w') as dl, open('/tmp/radiance-gpu-experiments.lock','w') as gl:
 fcntl.flock(dl,fcntl.LOCK_EX); fcntl.flock(gl,fcntl.LOCK_EX)
 for route in ['/manager/reload','/manager/restart?model=krea2']:
  status,raw=c.control(route); print(route,status,raw.decode(),flush=True); assert status in (200,202)
 time.sleep(2)
 for _ in range(120):
  s=c.get('/manager/status')
  if not s.get('manager',{}).get('rolling_restart',False): break
  time.sleep(1)
 else: raise RuntimeError('restart did not complete')
 status,raw=c.post('/mcp',{'jsonrpc':'2.0','id':1,'method':'tools/list','params':{}})
 (out/'mcp-tools.json').write_bytes(raw)
 assert status==200 and b'krea2-realism' in raw and b'0.3' in raw,(status,raw[:300])
 results=[]
 for cond,model in [('0.0','krea2'),('0.3','krea2-realism')]:
  stem=f'window_portrait_s231564_r{cond}'
  body=json.loads((root/f'{stem}.request.json').read_text()); body.pop('loras');body['model']=model
  (out/f'{model}.request.json').write_text(json.dumps(body,indent=2)+'\n')
  status,raw=c.post('/v1/images/generations',body)
  assert status==200,(status,raw[:500])
  response=json.loads(raw); png=base64.b64decode(response['data'][0].pop('b64_json'))
  assert png.startswith(b'\x89PNG\r\n\x1a\n')
  (out/f'{model}.png').write_bytes(png)
  (out/f'{model}.response.json').write_text(json.dumps(response,indent=2)+'\n')
  result={'model':model,'sha256':hashlib.sha256(png).hexdigest(),'matches_explicit_sweep':png==(root/f'{stem}.png').read_bytes()}
  results.append(result); print(json.dumps(result),flush=True); assert result['matches_explicit_sweep']
 (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
 (out/'status.json').write_text(json.dumps(c.get('/manager/status'),indent=2)+'\n')
 print('Live defaults, optional preset and MCP discovery verified.',flush=True)
