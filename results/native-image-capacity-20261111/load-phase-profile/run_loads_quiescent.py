#!/usr/bin/env python3
"""Two bounded load-only runs; no inference or production process changes."""
import hashlib,json,os,pathlib,subprocess,time,urllib.request
root=pathlib.Path('/opt/radiance');out=root/'results/native-image-capacity-20261111/load-phase-profile/quiescent';out.mkdir(exist_ok=True);profile=json.loads((root/'build/staged-qwen-capacity-20261111/qwen-edit.json').read_text());base=[x.replace('{port}','18591') for x in profile['command']];base[0]=str(root/'build/qwen-load-profile-20261111/radiance');env=os.environ.copy();env.update(profile['environment']);records=[]
for enabled in [True,False]:
 label='profile-on' if enabled else 'profile-off';cmd=base+(['--profile-ops'] if enabled else []);r={'label':label,'command':cmd,'inference_requests':0,'cache_state':'Observed only; no cache drop or eviction was requested by this client.'}
 r['active_compilers_before']=[]
 for entry in pathlib.Path('/proc').iterdir():
  if not entry.name.isdigit():continue
  try:
   comm=(entry/'comm').read_text().strip()
   if comm.startswith(('cc1','clang')) or comm in ('g++','c++','ninja','cmake'):r['active_compilers_before'].append({'pid':int(entry.name),'comm':comm})
  except OSError:pass
 r['wall_time_before_unix_ns']=time.time_ns()
 r['fincore_before']=subprocess.check_output(['fincore','--bytes','--output','RES,PAGES,SIZE,FILE',str(root/'build/qwen-edit-native-bench/qwen21-quark.rad')],text=True)
 log=(out/(label+'.log')).open('wb');begin=time.monotonic_ns();p=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT);r['pid']=p.pid
 try:
  for _ in range(6000):
   if p.poll() is not None:raise RuntimeError(f'server exited {p.returncode}')
   try:
    with urllib.request.urlopen('http://127.0.0.1:18591/health',timeout=1) as h:
     if h.status==200:break
   except Exception:pass
   time.sleep(.05)
  else:raise RuntimeError('startup timeout')
  r['spawn_to_health_seconds']=(time.monotonic_ns()-begin)/1e9
  r['process_io_after_health']=pathlib.Path(f'/proc/{p.pid}/io').read_text()
  r['fincore_after']=subprocess.check_output(['fincore','--bytes','--output','RES,PAGES,SIZE,FILE',str(root/'build/qwen-edit-native-bench/qwen21-quark.rad')],text=True)
  r['status']='loaded'
 except Exception as e:r.update(status='failed',error=str(e))
 finally:
  if p.poll() is None:
   p.terminate()
   try:p.wait(timeout=20)
   except subprocess.TimeoutExpired:p.kill();p.wait()
  log.close();r['exit_code']=p.returncode;records.append(r);(out/'runs.json').write_text(json.dumps(records,indent=2)+'\n');print(json.dumps(r),flush=True)
 if r['status']!='loaded':raise SystemExit(1)
