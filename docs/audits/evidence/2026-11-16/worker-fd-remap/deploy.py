import sys,json,subprocess,time,os,fcntl,hashlib
from pathlib import Path
sys.path.insert(0,'scripts')
from manager_client import Conf,Client
r=Path('runtime/fd-remap-fix');cfg=Conf('radiance.conf');c=Client(cfg.manager_url(),cfg.api_key())
with open('/tmp/radiance-deploy.lock','a') as dl,open('/tmp/radiance-gpu-experiments.lock','a') as gl:
 fcntl.flock(dl,fcntl.LOCK_EX);fcntl.flock(gl,fcntl.LOCK_EX)
 (r/'before-status.json').write_text(json.dumps(c.get('/manager/status'),indent=2)+'\n')
 checked=subprocess.run(['build/bin/radiance-manager','--check'],capture_output=True,text=True);(r/'config-check.log').write_text(checked.stdout+checked.stderr);assert checked.returncode==0
 subprocess.run(['systemctl','restart','radiance-manager'],check=True)
 for _ in range(120):
  try:
   state=c.get('/manager/status');break
  except Exception:time.sleep(1)
 else:raise RuntimeError('manager did not return')
 pid=subprocess.check_output(['systemctl','show','radiance-manager','-p','MainPID','--value'],text=True).strip()
 limits=Path('/proc/'+pid+'/limits').read_text();(r/'manager-limits.txt').write_text(limits)
 line=next(x for x in limits.splitlines() if x.startswith('Max open files'));print('Manager',pid,line,flush=True);assert line.split()[3]=='1024',line
 status,raw=c.control('/manager/start?model=radiance-swift',timeout=180);print('Swift start',status,raw.decode(),flush=True);assert status==200
 request={'model':'radiance-swift','messages':[{'role':'user','content':'Say hello in one short sentence.'}],'max_tokens':24,'temperature':0,'stream':False}
 (r/'live.request.json').write_text(json.dumps(request,indent=2)+'\n')
 status,raw=c.post('/v1/chat/completions',request,timeout=120);print('Completion HTTP',status,flush=True);assert status==200,(status,raw[:400])
 response=json.loads(raw);assert response.get('choices'),response
 (r/'live.response.json').write_text(json.dumps(response,indent=2)+'\n')
 (r/'after-status.json').write_text(json.dumps(c.get('/manager/status'),indent=2)+'\n')
 fds={}
 for name in os.listdir('/proc/'+pid+'/fd'):
  try:fds[name]=os.readlink('/proc/'+pid+'/fd/'+name)
  except OSError:pass
 (r/'manager-fds.json').write_text(json.dumps(fds,indent=2)+'\n');print('Manager open FDs',len(fds),flush=True)
 manifest={'manager_pid':int(pid),'soft_nofile':1024,'open_fds':len(fds),'swift_http_status':status,'manager_binary_sha256':hashlib.file_digest(open('build/bin/radiance-manager','rb'),'sha256').hexdigest()}
 (r/'deployment.json').write_text(json.dumps(manifest,indent=2)+'\n')
