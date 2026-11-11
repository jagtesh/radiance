import urllib.request,time,json,pathlib,base64,threading,sys
root=pathlib.Path('/opt/radiance/build/native-image-bench');name,endpoint=sys.argv[1:3]; payload=(root/(name+'-request.json')).read_bytes();rows=[]
for attempt in range(60):
 try:
  urllib.request.urlopen('http://127.0.0.1:18421/health',timeout=1).close();break
 except OSError:time.sleep(1)
for i in range(3):
 peak=[0];stop=threading.Event()
 def sample():
  while not stop.is_set():
   peak[0]=max(peak[0],int(pathlib.Path('/sys/class/drm/card5/device/mem_info_vram_used').read_text()));stop.wait(.02)
 t=threading.Thread(target=sample);t.start();start=time.perf_counter()
 try:
  try:
   with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:18421/v1/images/'+endpoint,data=payload,headers={'Content-Type':'application/json'}),timeout=180) as r: status=r.status;j=json.load(r)
  except urllib.error.HTTPError as e:status=e.code;j=json.load(e)
 finally:stop.set();t.join()
 row={'run':i,'status':status,'seconds':time.perf_counter()-start,'peak_device_used_bytes':peak[0]};rows.append(row)
 if status==200:(root/f'{name}-warm-{i}.png').write_bytes(base64.b64decode(j['data'][0]['b64_json']))
 else:row['error']=j
 print(json.dumps(row),flush=True)
 if status!=200:break
(root/(name+'-warm.json')).write_text(json.dumps(rows,indent=2)+'\n')
