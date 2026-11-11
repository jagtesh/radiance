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
payload=json.loads(pathlib.Path('/opt/radiance/build/qwen-edit-native-bench/benchmark-request.json').read_text());payload['model']='qwen-edit'
with concurrent.futures.ThreadPoolExecutor() as pool:
 start=time.monotonic();job=pool.submit(call,'/v1/images/edits',payload);time.sleep(.3);swap=pool.submit(call,'/upstream/qwen-image/health');s,b=job.result();edit_end=time.monotonic();assert s==200,(s,b);s,b=swap.result();swap_end=time.monotonic();assert s==200,(s,b)
assert swap_end>=edit_end
snapshot('in-flight edit completed before swap')
s,b=call('/api/models/unload',{});assert s==200
r=json.loads((D/'receipt.json').read_text());r['inflight_swap']={'edit_seconds':edit_end-start,'swap_seconds':swap_end-start,'edit_status':200,'swap_status':200,'snapshot':rows[-1]};(D/'receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r['inflight_swap']),flush=True)
