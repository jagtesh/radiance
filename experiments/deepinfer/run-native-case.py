#!/usr/bin/env python3
"""Run one dedicated-GPU component experiment and restore service states."""
import argparse, hashlib, importlib.util, json, signal, subprocess, time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
spec=importlib.util.spec_from_file_location('bench',Path(__file__).with_name('bench.py'));b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
def interrupted(signum,frame): raise KeyboardInterrupt(f'signal {signum}')
signal.signal(signal.SIGTERM,interrupted)
out=Path(a.out);out.mkdir(parents=True,exist_ok=False);states={s:b.state(s) for s in b.SERVICES};cmd=a.command[1:] if a.command[0]=='--' else a.command
r={'command':cmd,'services_before':states,'sha256':{x:hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in cmd if Path(x).is_file() and Path(x).stat().st_size<100000000},'ok':False}
try:
 assert not b.http('http://127.0.0.1:8000','/health').get('in_flight')
 q=b.http('http://127.0.0.1:8188','/queue');assert not q.get('queue_running') and not q.get('queue_pending')
 subprocess.run(['systemctl','stop',*b.SERVICES],check=True)
 start=time.monotonic();proc=subprocess.run(cmd,env=b.runtime_env(),stdout=(out/'measurements.jsonl').open('w'),stderr=(out/'stderr.log').open('w'),timeout=1200)
 r.update(returncode=proc.returncode,elapsed_s=time.monotonic()-start,ok=proc.returncode==0)
finally:
 for s in reversed(b.SERVICES):
  if states[s]=='active':subprocess.run(['systemctl','start',s],check=False)
 for service,url,path in [('radiance-swift.service','http://127.0.0.1:8000','/health'),('comfyui.service','http://127.0.0.1:8188','/queue')]:
  if states[service]!='active':continue
  for _ in range(180):
   try:b.http(url,path);break
   except Exception:time.sleep(1)
  else:raise RuntimeError('Service did not become ready: '+url)
 r['services_after']={s:b.state(s) for s in b.SERVICES};(out/'invocation.json').write_text(json.dumps(r,indent=2)+'\n')
if not r['ok']:raise SystemExit(1)
