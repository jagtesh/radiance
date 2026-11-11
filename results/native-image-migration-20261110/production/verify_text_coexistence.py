import urllib.request,urllib.error,json,pathlib,time,base64,hashlib
r=pathlib.Path('/opt/radiance');out=r/'results/native-image-migration-20261110/production';rows=[]
def call(path,body=None):
 req=urllib.request.Request('http://127.0.0.1:8000'+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer local'})
 try:
  with urllib.request.urlopen(req,timeout=240) as f:return f.status,f.read()
 except urllib.error.HTTPError as e:return e.code,e.read()

s,b=call('/upstream/qwen-edit/health');assert s==200,(s,b)
t=time.monotonic();s,b=call('/v1/chat/completions',{'model':'radiance-swift','messages':[{'role':'user','content':'Reply with READY.'}],'max_tokens':16,'temperature':0});text={'status':s,'seconds':time.monotonic()-t,'response':json.loads(b)};assert s==200,text
body=json.loads((r/'build/qwen-edit-native-bench/benchmark-request.json').read_text());body['model']='qwen-edit';t=time.monotonic();s,b=call('/v1/images/edits',body);edit={'status':s,'seconds':time.monotonic()-t};assert s==200,(s,b);edit['sha256']=hashlib.sha256(base64.b64decode(json.loads(b)['data'][0]['b64_json'])).hexdigest()
running=json.loads(call('/running')[1]);leases=json.loads((r/'build/llama-swap/gpu-budget/leases.json').read_text());assert {x['model'] for x in leases}=={'qwen-edit','radiance-swift'}
s,b=call('/api/models/unload/qwen-edit',{});assert s==200,(s,b)
result={'text':text,'edit':edit,'running_together':running,'leases_together':leases,'running_after_image_unload':json.loads(call('/running')[1]),'leases_after_image_unload':json.loads((r/'build/llama-swap/gpu-budget/leases.json').read_text())};(out/'text-coexistence.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
