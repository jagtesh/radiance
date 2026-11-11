import urllib.request,urllib.error,json,pathlib,time,base64,hashlib,concurrent.futures
D=pathlib.Path('/opt/radiance/results/native-image-migration-20261110/residency');rows=[]
def call(path,body=None):
 r=urllib.request.Request('http://127.0.0.1:18430'+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 try:
  with urllib.request.urlopen(r,timeout=180) as f:return f.status,f.read()
 except urllib.error.HTTPError as e:return e.code,e.read()
def snapshot(label):
 status,body=call('/running');leases=json.loads((D/'state/leases.json').read_text());row={'step':label,'running_status':status,'running':json.loads(body),'leases':leases,'device_bytes':int(pathlib.Path('/sys/class/drm/card5/device/mem_info_vram_used').read_text())};rows.append(row);print(json.dumps(row),flush=True)
def load(mid):
 s,b=call('/upstream/'+mid+'/health');assert s==200,(s,b);snapshot('loaded '+mid)
load('qwen-edit');load('kroma-031')
assert {r['model'] for r in rows[-1]['leases']}=={'qwen-edit','kroma-031'}
kroma_pid=next(r['pid'] for r in rows[-1]['leases'] if r['model']=='kroma-031')
payload=json.loads(pathlib.Path('/opt/radiance/build/qwen-edit-native-bench/benchmark-request.json').read_text());payload['model']='qwen-edit'
s,b=call('/v1/images/edits',payload);assert s==200,(s,b);image=base64.b64decode(json.loads(b)['data'][0]['b64_json']);(D/'edit.png').write_bytes(image);assert hashlib.sha256(image).hexdigest()=='5b15e5c3caaa4e207180b5f9e8541424c798da0d96ed48e7bc5b09cdc3266027'
load('qwen-image');assert {r['model'] for r in rows[-1]['leases']}=={'qwen-image','kroma-031'};assert next(r['pid'] for r in rows[-1]['leases'] if r['model']=='kroma-031')==kroma_pid
s,b=call('/upstream/qwen-image/v1/images/generations',{'prompt':'test','size':'1024x1024'});assert s==400,(s,b);rows.append({'step':'oversized request rejected','status':s,'body':b.decode()})
s,b=call('/api/models/unload/qwen-image',{});assert s==200,(s,b);snapshot('selective unload qwen-image');assert [r['model'] for r in rows[-1]['leases']]==['kroma-031'];assert rows[-1]['leases'][0]['pid']==kroma_pid
load('qwen-edit');s,b=call('/api/models/unload',{});assert s==200,(s,b);snapshot('unload all');assert rows[-1]['leases']==[]
(D/'receipt.json').write_text(json.dumps({'passed':True,'scope':'isolated native router, real GPU; no live text model coexistence test','edit_output_identical':True,'steps':rows},indent=2)+'\n')
