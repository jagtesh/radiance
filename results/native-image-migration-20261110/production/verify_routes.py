import urllib.request,urllib.error,json,pathlib,time,base64,hashlib
r=pathlib.Path('/opt/radiance');out=r/'results/native-image-migration-20261110/production';rows=[]
def call(path,body=None):
 req=urllib.request.Request('http://127.0.0.1:8000'+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer local'})
 try:
  with urllib.request.urlopen(req,timeout=240) as f:return f.status,f.read()
 except urllib.error.HTTPError as e:return e.code,e.read()
fixtures=[('qwen-edit','edits','build/qwen-edit-native-bench/benchmark-request.json'),('qwen-image','generations',None),('kroma-031','generations','build/native-image-bench/kroma-031-request.json'),('kroma-enhance','edits','build/native-image-bench/kroma-enhance-request.json')]
for mid,endpoint,file in fixtures:
 body=json.loads((r/file).read_text()) if file else {'prompt':'A red ceramic teapot on a wooden kitchen table, soft window light, photograph','size':'512x512','steps':25,'seed':43}
 body['model']=mid;t=time.monotonic();s,b=call('/v1/images/'+endpoint,body);row={'model':mid,'status':s,'seconds':time.monotonic()-t};rows.append(row)
 if s==200:
  img=base64.b64decode(json.loads(b)['data'][0]['b64_json']);(out/(mid+'.png')).write_bytes(img);row['output_sha256']=hashlib.sha256(img).hexdigest()
 else:row['error']=b.decode()
 row['running']=json.loads(call('/running')[1]);row['leases']=json.loads((r/'build/llama-swap/gpu-budget/leases.json').read_text());(out/'live.json').write_text(json.dumps({'requests':rows},indent=2)+'\n');print(json.dumps(row),flush=True);assert s==200,row
s,b=call('/api/models/unload/kroma-enhance',{});assert s==200,(s,b)
result={'requests':rows,'selective_unload_status':s,'running_after_unload':json.loads(call('/running')[1]),'leases_after_unload':json.loads((r/'build/llama-swap/gpu-budget/leases.json').read_text())};(out/'live.json').write_text(json.dumps(result,indent=2)+'\n')
