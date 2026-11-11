#!/usr/bin/env python3
"""HTTP qualification client and process monitor; all inference remains native C++."""
import base64, hashlib, json, os, pathlib, re, struct, subprocess, threading, time, urllib.error, urllib.request, uuid
ROOT = pathlib.Path('/opt/radiance')
STAGE = ROOT/'build/staged-qwen-capacity-20261111'
OUT = ROOT/'results/native-image-capacity-20261111/gpu'
OUT.mkdir(parents=True, exist_ok=True)
PORT = 18591
BASE = f'http://127.0.0.1:{PORT}'
REFS = [ROOT/'results/native-image-migration-20261110/production/qwen-edit.png', ROOT/'results/image-budget-v2/live-edits-and-resolutions/qwen-edit-input-1024x512.png']
profile = json.loads((STAGE/'qwen-edit.json').read_text())
command = [x.replace('{port}', str(PORT)) for x in profile['command']]
receipt = {'status':'running','command':command,'reference_order':[str(p.relative_to(ROOT)) for p in REFS], 'cases':[], 'samples':[]}
stop = threading.Event()
phase = 'startup'

def save():
    p=OUT/'receipt.json'; t=p.with_suffix('.tmp'); t.write_text(json.dumps(receipt,indent=2)+'\n'); t.replace(p)

def device_bytes():
    return int(pathlib.Path('/sys/class/drm/card5/device/mem_info_vram_used').read_text())

def memory(pid):
    clients={}
    for f in pathlib.Path(f'/proc/{pid}/fdinfo').glob('*'):
        try: lines=f.read_text().splitlines()
        except (OSError,PermissionError): continue
        fields={s.split(':',1)[0]:s.split(':',1)[1].strip() for s in lines if s.startswith('drm-') and ':' in s}
        if 'drm-client-id' in fields: clients[fields['drm-client-id']]=fields
    def val(f,key):
        if key not in f: return None
        a=f[key].split(); scale={'KiB':1024,'MiB':1048576,'bytes':1,'B':1}.get(a[1] if len(a)>1 else 'B',1)
        return int(a[0])*scale
    residents=[val(f,'drm-resident-vram') for f in clients.values()]
    shared=[val(f,'drm-shared-vram') or 0 for f in clients.values()]
    resident=sum(x for x in residents if x is not None) if any(x is not None for x in residents) else None
    return {'clients':clients,'resident_vram_bytes':resident,'private_resident_vram_bytes':None if resident is None else resident-sum(shared)}

def sample(pid):
    while not stop.is_set():
        try:
            m=memory(pid); receipt['samples'].append({'monotonic':time.monotonic(),'phase':phase,'device_vram_bytes':device_bytes(),**m})
        except (OSError,ValueError): pass
        stop.wait(.2)

def http(path,body=None,content_type=None,timeout=600):
    req=urllib.request.Request(BASE+path, data=body, headers={'Content-Type':content_type} if content_type else {})
    try:
        with urllib.request.urlopen(req,timeout=timeout) as r: return r.status,dict(r.headers),r.read()
    except urllib.error.HTTPError as e: return e.code,dict(e.headers),e.read()

def multipart(payload):
    boundary='native-qwen-'+uuid.uuid4().hex
    parts=[]
    for k,v in payload.items():
        if k=='images': continue
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for i,p in enumerate(REFS):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="images[]"; filename="reference-{i+1}.png"\r\nContent-Type: image/png\r\n\r\n'.encode()+p.read_bytes()+b'\r\n')
    parts.append(f'--{boundary}--\r\n'.encode())
    return b''.join(parts),f'multipart/form-data; boundary={boundary}'

save()
receipt['initial_device_vram_bytes']=device_bytes()
log=(OUT/'server.log').open('wb')
proc=None
try:
    env=os.environ.copy();env.update(profile.get('environment',{}))
    proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
    receipt['pid']=proc.pid
    monitor=threading.Thread(target=sample,args=(proc.pid,),daemon=True);monitor.start()
    deadline=time.monotonic()+300
    while True:
        if proc.poll() is not None: raise RuntimeError(f'isolated native server exited {proc.returncode}')
        try:
            status,_,raw=http('/health',timeout=2)
            if status==200: break
        except (OSError,urllib.error.URLError): pass
        if time.monotonic()>deadline: raise RuntimeError('isolated startup timed out')
        time.sleep(.25)
    for name in ['capacity','server_info']:
        status,_,raw=http('/'+name,timeout=5)
        try: data=json.loads(raw)
        except ValueError: data=raw.decode(errors='replace')
        receipt[name]={'status':status,'body':data}
    cases=json.loads((STAGE/'requests/cases.json').read_text())
    repeat=next(c for c in cases if c['id']=='edit-1024x1024-2refs').copy();repeat['id']='edit-1024x1024-2refs-repeat'
    cases = [next(c for c in cases if c["id"]=="edit-1024x1024-2refs"), repeat] + [c for c in cases if c["id"]!="edit-1024x1024-2refs"]
    for case in cases:
        phase=case['id']; payload=json.loads((ROOT/case['request_path']).read_text())
        body,ctype=multipart(payload) if case['references'] else (json.dumps(payload).encode(),'application/json')
        before=len(receipt['samples']); begin=time.monotonic()
        status,headers,raw=http(case['endpoint'],body,ctype)
        elapsed=time.monotonic()-begin
        record={**case,'status':status,'seconds':elapsed,'request_content_type':ctype.split(';')[0]}
        try: data=json.loads(raw)
        except ValueError: data={'raw':raw[:4000].decode(errors='replace')}
        if status==200 and data.get('data'):
            encoded=base64.b64decode(data['data'][0]['b64_json']); path=OUT/(case['id']+'.png');path.write_bytes(encoded)
            width,height=struct.unpack('>II',encoded[16:24])
            record.update(output=str(path.relative_to(ROOT)),png_sha256=hashlib.sha256(encoded).hexdigest(),width=width,height=height)
            if (width,height)!=(case['expected_width'],case['expected_height']): raise RuntimeError(f'wrong canvas: {record}')
            data['data']=[{k:v for k,v in x.items() if k!='b64_json'} for x in data['data']]
        record['response']=data
        measurements=receipt['samples'][before:]
        record['peak_device_vram_bytes']=max((m['device_vram_bytes'] for m in measurements),default=None)
        record['peak_private_resident_vram_bytes']=max((m['private_resident_vram_bytes'] for m in measurements if m['private_resident_vram_bytes'] is not None),default=None)
        receipt['cases'].append(record);save()
        print(json.dumps({k:record.get(k) for k in ['id','status','seconds','width','height','png_sha256','peak_private_resident_vram_bytes']}),flush=True)
        if status!=200: raise RuntimeError(f'HTTP {status} for {case["id"]}: {data}')
    a=next(c for c in receipt['cases'] if c['id']=='edit-1024x1024-2refs');b=next(c for c in receipt['cases'] if c['id']=='edit-1024x1024-2refs-repeat')
    receipt['seed_repeat_png_identical']=a['png_sha256']==b['png_sha256']
    receipt['status']='passed' if receipt['seed_repeat_png_identical'] else 'seed_repeat_mismatch'
except Exception as e:
    receipt['status']='failed';receipt['error']=str(e);print(str(e),flush=True)
finally:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=20)
        except subprocess.TimeoutExpired: proc.kill();proc.wait()
    stop.set()
    if 'monitor' in locals():monitor.join(timeout=2)
    receipt['isolated_server_exit']=None if proc is None else proc.returncode
    receipt['peak_device_vram_bytes']=max((m['device_vram_bytes'] for m in receipt['samples']),default=None)
    receipt['peak_private_resident_vram_bytes']=max((m['private_resident_vram_bytes'] for m in receipt['samples'] if m['private_resident_vram_bytes'] is not None),default=None)
    save();log.close()
if receipt['status']!='passed':raise SystemExit(1)
