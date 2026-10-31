#!/usr/bin/env python3
"""Restore and run the validated native linear DFlash2 compatibility profile.

Default: foreground localhost server until Ctrl-C. --prepare-only does no GPU
work; --smoke-test-and-exit tests the SAME launcher then stops its own server.
Original executable/models are verified and never replaced. No service changes.
"""
import argparse,datetime,fcntl,hashlib,json,lzma,os,re,shutil,signal,socket,subprocess,sys,tarfile,threading,time,urllib.error,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as source:
  while block:=source.read(8*1024*1024):h.update(block)
 return h.hexdigest()

def available():
 return int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024

def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')

def verified_file(spec,download):
 path=Path(spec['path'])
 if not path.exists():
  if not download:raise RuntimeError(f'Missing {path}; --download-missing restores the pinned publisher file')
  path.parent.mkdir(parents=True,exist_ok=True);needed=spec['bytes']+1024**3
  if shutil.disk_usage(path.parent).free<needed or available()<needed+4*1024**3:raise RuntimeError(f'Insufficient storage/RAM headroom for {path.name} ({spec["bytes"]}bytes); no files removed')
  partial=path.with_name(path.name+'.part');assert not partial.exists(),f'Existing partial preserved: {partial}'
  h=hashlib.sha256();count=0
  with urllib.request.urlopen(spec['url'],timeout=60) as response,partial.open('xb') as target:
   while block:=response.read(8*1024*1024):
    target.write(block);h.update(block);count+=len(block)
    if count>spec['bytes']:raise RuntimeError('Publisher download exceeds pinned size')
  if count!=spec['bytes'] or h.hexdigest()!=spec['sha256']:raise RuntimeError(f'Checksum/size mismatch; preserved {partial}')
  partial.rename(path)
 if path.stat().st_size!=spec['bytes'] or sha(path)!=spec['sha256']:raise RuntimeError(f'Pinned file verification failed: {path}; original preserved')
 return path.resolve()

def restore_engine(config,state):
 engine=Path(config['engine']).resolve()
 if not engine.exists():
  snapshot=ROOT/config['engine_snapshot'];archive=snapshot/'megacapybara.xz';assert sha(archive)==config['engine_archive_sha256'],'Native ELF archive hash mismatch'
  restored=state/'native-engine';restored.mkdir(exist_ok=True);engine=restored/'megacapybara'
  if not engine.exists():
   raw=lzma.decompress(archive.read_bytes());assert len(raw)==config['engine_bytes'] and hashlib.sha256(raw).hexdigest()==config['engine_sha256'];engine.write_bytes(raw);engine.chmod(0o755)
  settings=restored/'settings.json'
  if not settings.exists():
   raw=(snapshot/'settings.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==config['settings_sha256'];settings.write_bytes(raw)
 assert sha(engine)==config['engine_sha256'],'Original/restored native ELF hash mismatch; existing file preserved'
 settings=engine.parent/'settings.json';assert sha(settings)==config['settings_sha256'],'Native settings hash mismatch; existing file preserved'
 return engine,settings

def prepare(config,download):
 state=Path(config['state_directory']).resolve();state.mkdir(parents=True,exist_ok=True)
 engine,settings=restore_engine(config,state)
 print('Verifying genuine target and drafter files...',flush=True)
 target=verified_file(config['target'],download);draft=verified_file(config['drafter'],download)
 runtime=state/'runtime/zluda'
 if not(runtime/'libcuda.so.1').exists():
  archive=verified_file(config['runtime_archive'],download);staging=state/'runtime';staging.mkdir(exist_ok=True)
  with tarfile.open(archive,'r:gz') as source:source.extractall(staging,filter='data')
 assert sha(runtime/'libcuda.so.1')==config['runtime_library_sha256'],'Runtime library hash mismatch'
 audit_name=config.get('audit_filename','tensor_audit-v23.so');audit=state/audit_name;audit_snapshot=ROOT/config['audit_snapshot']
 if not audit.exists():
  data=lzma.decompress((audit_snapshot/(audit_name+'.xz')).read_bytes());assert hashlib.sha256(data).hexdigest()==config['audit_sha256'];audit.write_bytes(data)
 assert sha(audit)==config['audit_sha256'],'Compatibility library hash mismatch'
 snapshot=ROOT/config['ptx_snapshot'];overrides=state/config.get('overrides_directory','overrides-v6')
 payloads=json.loads((ROOT/config['ptx_manifest'] if config.get('ptx_manifest') else snapshot/'overrides-v6.json').read_text())
 if not overrides.exists():
  subprocess.run([sys.executable,str(snapshot/'restore-overrides.py'),str(overrides)],check=True)
  for replacement in config.get('ptx_replacements',[]):
   item=next(item for item in payloads if item['original_fatbin_sha256']==replacement['original_fatbin_sha256']);data=lzma.decompress((ROOT/replacement['archive']).read_bytes());assert hashlib.sha256(data).hexdigest()==item['replacement_sha256'];assert len(data)==item['replacement_bytes'];path=overrides/(item['original_fatbin_sha256']+'.ptx');path.write_bytes(data);path.with_name(path.name+'.sha256').write_text(item['replacement_sha256']+'\n')
  write(overrides/'manifest.json',payloads)
 for item in payloads:
  path=overrides/(item['original_fatbin_sha256']+'.ptx');assert sha(path)==item['replacement_sha256'];assert path.with_name(path.name+'.sha256').read_text().strip()==item['replacement_sha256']
 rocm=Path(config['rocm_library_directory']);assert rocm.is_dir(),'ROCm library directory missing'
 result={'state':str(state),'engine':str(engine),'settings':str(settings),'settings_sha256':config['settings_sha256'],'target':str(target),'drafter':str(draft),'runtime':str(runtime),'audit':str(audit),'overrides':str(overrides),'rocm':str(rocm),'profile':config['profile'],'engine_sha256':config['engine_sha256'],'target_sha256':config['target']['sha256'],'drafter_sha256':config['drafter']['sha256'],'audit_sha256':config['audit_sha256'],'runtime_library_sha256':config['runtime_library_sha256'],'ptx_payloads':payloads};write(state/'prepared.json',result);return result

def terminate(child):
 if child.poll() is None:
  try:os.killpg(child.pid,signal.SIGTERM)
  except ProcessLookupError:return
  try:child.wait(timeout=5)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)

def reject_occupied_port(host,port):
 # A completed preflight is followed by exact PID ownership checks on every HTTP
 # operation; another listener winning the close/Popen race cannot receive a request.
 with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as probe:
  probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
  probe.bind((host,port))

class ForeignListenerError(RuntimeError):pass

def listener_owner(pid,host,port):
 expected=socket.inet_aton(host)[::-1].hex().upper()+f':{port:04X}'
 entries=[]
 for line in Path(f'/proc/{pid}/net/tcp').read_text().splitlines()[1:]:
  fields=line.split()
  if fields[1]==expected and fields[3]=='0A':entries.append(fields[9])
 if not entries:return None
 owned=set()
 for descriptor in Path(f'/proc/{pid}/fd').iterdir():
  try:link=os.readlink(descriptor)
  except FileNotFoundError:continue
  if link.startswith('socket:['):owned.add(link[8:-1])
 if any(inode not in owned for inode in entries):raise ForeignListenerError(f'Listening socket is not owned by native child PID {pid}')
 return {'pid':pid,'host':host,'port':port,'socket_inodes':sorted(entries),'verified_monotonic':time.monotonic()}

def diagnostic_failures(out,maximum_log_bytes):
 logs=[];size=0
 for name in ('stdout.log','stderr.log'):
  path=out/name
  if path.exists():size+=path.stat().st_size;logs.append(path.read_text(errors='replace'))
 failures=[]
 if size>maximum_log_bytes:failures.append('Bounded diagnostic log size exceeded')
 if list((out/'tensor').glob('*capture-complete')) or re.search(r'\[MC_KERNEL_(?:LOOKUP|FUNCTION)\].*rc=[1-9]|\[MC_LAUNCH_ERROR\]|rejected=unsupported_contract|GPU step failed','\n'.join(logs)):failures.append('Real kernel/runtime/tensor correctness failure')
 return failures

def final_pass(report,expected):
 return bool(report.get('smoke_assertions_passed') and not report.get('error') and not report.get('watchdog_errors') and report.get('engine_sha256_after')==expected and report.get('isolated_engine_sha256_after')==expected)

def build_environment(config,prepared,out):
 state=Path(prepared['state'])
 runtime=Path(prepared['runtime']);env=os.environ.copy();env.update(LD_LIBRARY_PATH=':'.join(([str(runtime/'trace')] if config['trace_enabled'] else [])+[str(runtime),prepared['rocm']]),LD_AUDIT=prepared['audit'],ZLUDA_CUDA_LIB=str(runtime/'libcuda.so.1'),MC_REAL_CUDA_LIB=str(runtime/'libcuda.so.1'),MC_PTX_OVERRIDE_DIR=prepared['overrides'],XDG_CACHE_HOME=str(state/'compiler-cache'),ZLUDA_LOG_DIR=str(out/'zluda-log'),ZLUDA_LOG_ENABLE='true',HETGPU_STRICT='1',MEGACAPYBARA_NO_GRAPHS='1',MEGACAPYBARA_NO_PDL='1',MEGACAPYBARA_PREFILL_ROWS='1',MEGACAPYBARA_PREFILL_CHUNK='16',MEGACAPYBARA_GEMM_ROWS='95',MEGACAPYBARA_MK='0',MEGACAPYBARA_DN_MULTI_MIN='1',MC_FUSED_SEQUENCE='1',MC_ATTN_COMPACT_LDS='1',MC_COPY2D_ONE_ROW='1',MC_COPY2D_ROWS='1',MC_TENSOR_SENTINEL=str(out/'observer-enabled'),MC_TENSOR_OUTPUT_DIR=str(out/'tensor'));env.pop('MEGACAPYBARA_DN_VERIFY_SEQ',None)
 if config.get('forest_enabled'):
  env['MC_FOREST_AUDIT']='1';env['MEGACAPYBARA_DN_SPLIT']='0'
 # Preserve the validated loader profile even if the calling shell has other MC flags.
 for key in list(env):
  if key.startswith(('MC_','MEGACAPYBARA_')) and key not in {'MC_REAL_CUDA_LIB','MC_PTX_OVERRIDE_DIR','MC_FUSED_SEQUENCE','MC_ATTN_COMPACT_LDS','MC_COPY2D_ONE_ROW','MC_COPY2D_ROWS','MC_TENSOR_SENTINEL','MC_TENSOR_OUTPUT_DIR','MEGACAPYBARA_NO_GRAPHS','MEGACAPYBARA_NO_PDL','MEGACAPYBARA_PREFILL_ROWS','MEGACAPYBARA_PREFILL_CHUNK','MEGACAPYBARA_GEMM_ROWS','MEGACAPYBARA_MK','MEGACAPYBARA_DN_MULTI_MIN'} | ({'MC_FOREST_AUDIT','MEGACAPYBARA_DN_SPLIT'} if config.get('forest_enabled') else set()):env.pop(key)
 return env

def build_command(config,prepared,executable):
 command=[str(executable),'--model',prepared['target'],'--drafter',prepared['drafter'],'--no-vision','--max-context',str(config['context']),'--max-concurrency','1','--ram-tier-gb','0','--disk-tier-gb','0','--vram-check-minutes','0','--vram-reserve-gb','2','--host',config['host'],'--port',str(config['port']),'--no-tui','--log-level','debug','--activations','fp8','--kv-mode','16/16','--no-prompt-reuse','--speculator','dflash2','--draft-tree',str(config.get('draft_tree',0)),'--no-draft-tree-sampled','--draft-len',str(config.get('draft_len',1))]
 return command

def run(config,prepared,smoke):
 state=Path(prepared['state']);stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S')+f'-{os.getpid()}';out=state/'runs'/stamp;out.mkdir(parents=True);(out/'tensor').mkdir();executable=out/'megacapybara';shutil.copy2(prepared['engine'],executable);shutil.copy2(prepared.get('settings',Path(prepared['engine']).parent/'settings.json'),out/'settings.json');assert sha(executable)==config['engine_sha256']
 env=build_environment(config,prepared,out);command=build_command(config,prepared,executable)
 report={'profile':config['profile'],'command':command,'prepared':prepared,'configuration':config,'environment_overrides':{k:v for k,v in env.items() if k.startswith(('MC_','MEGACAPYBARA_','LD_','ZLUDA_','XDG_'))},'smoke_test_requested':smoke,'passed':False,'throughput_valid':False};write(out/'receipt.json',report);done=threading.Event();errors=[];started=time.monotonic();child=None
 def request(path,body=None,timeout=2):
  if child is None or child.poll() is not None:raise RuntimeError('Native child is not running')
  owner=listener_owner(child.pid,config['host'],config['port'])
  if owner is None:raise ConnectionRefusedError('Native child has no owned listening socket yet')
  write(out/'api-listener-owner.json',owner)
  req=urllib.request.Request(f'http://{config["host"]}:{config["port"]}'+path,data=json.dumps(body).encode() if body else None,headers={'Content-Type':'application/json'})
  with urllib.request.urlopen(req,timeout=timeout) as response:return json.load(response)
 def watch():
  while not done.wait(.5):
   if available()<config['minimum_available_gib']*1024**3:errors.append('Host memory floor');break
   found=diagnostic_failures(out,config['maximum_log_bytes'])
   if found:errors.extend(found);break
   if config['observer_enabled'] and f'0 of {config["context"]-400} prompt tokens reused' in(out/'stdout.log').read_text(errors='replace'):(out/'observer-enabled').touch()
  if errors and child is not None:terminate(child)
 def stop_signal(*_):
  done.set()
  if child is not None and child.poll() is None:
   try:os.killpg(child.pid,signal.SIGTERM)
   except ProcessLookupError:pass
 signal.signal(signal.SIGINT,stop_signal);signal.signal(signal.SIGTERM,stop_signal)
 try:
  with open(config['gpu_lock'],'a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   if available()<config['minimum_available_gib']*1024**3:raise RuntimeError('Insufficient host memory before startup')
   reject_occupied_port(config['host'],config['port'])
   with(out/'stdout.log').open('wb') as stdout,(out/'stderr.log').open('wb') as stderr:child=subprocess.Popen(command,cwd=out,env=env,stdout=stdout,stderr=stderr,start_new_session=True)
   report['pid']=child.pid;write(out/'receipt.json',report);watcher=threading.Thread(target=watch,daemon=True);watcher.start();print(f'Native warmups underway. Logs: {out}',flush=True)
   try:
    deadline=time.monotonic()+config['startup_timeout_seconds']
    while not done.is_set() and child.poll() is None:
     if errors:raise RuntimeError(errors[-1])
     if time.monotonic()>deadline:raise TimeoutError('Bounded native startup timeout')
     try:models=request('/v1/models');break
     except(OSError,ValueError,urllib.error.HTTPError):time.sleep(.25)
    else:raise RuntimeError(f'Engine stopped before API readiness: {child.poll()}')
    report['startup_seconds']=time.monotonic()-started;write(out/'models.json',models)
    if config['observer_enabled']:(out/'observer-enabled').touch()
    print(f'Ready: http://{config["host"]}:{config["port"]}/v1/chat/completions',flush=True)
    if smoke:
     for label,prompt,cap in [('hello','Reply with exactly HELLO and no other text.',16),('json','Compute 17 + 25. Return a JSON object with one key named answer and the integer result. Return only JSON.',32)]:
      body=dict(model=models['data'][0]['id'],messages=[dict(role='user',content=prompt)],max_tokens=cap,temperature=0,seed=42,stream=False,reasoning_effort='none',chat_template_kwargs=dict(enable_thinking=False));write(out/(label+'-request.json'),body);response=request('/v1/chat/completions',body,600);write(out/(label+'-response.json'),response);choice=response['choices'][0];text=choice['message'].get('content','') or '';assert choice['finish_reason']=='stop';assert text.strip()=='HELLO' if label=='hello' else json.loads(text)=={'answer':42}
     write(out/'stats-after-smoke.json',request('/stats'));report['smoke_assertions_passed']=True;print('HELLO and JSON42 assertions passed; final cleanup checks pending.',flush=True)
    else:
     while not done.wait(.5) and child.poll() is None:
      if errors:raise RuntimeError(errors[-1])
     report['stopped_by_signal']=done.is_set()
     if child.poll() is not None and not done.is_set():raise RuntimeError(f'Native child exited unexpectedly: {child.returncode}')
   finally:
    done.set()
    if child is not None:
     report['shutdown_initiated_by_launcher']=child.poll() is None
     if not report['shutdown_initiated_by_launcher'] and not report.get('stopped_by_signal'):report.setdefault('error',f'Native child exited before controlled shutdown: {child.returncode}')
     terminate(child)
    watcher.join(timeout=3)
 except Exception as error:report['error']=f'{type(error).__name__}: {error}'
 finally:
  for failure in diagnostic_failures(out,config['maximum_log_bytes']):
   if failure not in errors:errors.append(failure)
  report.update(elapsed_seconds=time.monotonic()-started,engine_sha256_after=sha(prepared['engine']),isolated_engine_sha256_after=sha(executable),watchdog_errors=errors,returncode=child.returncode if child else None)
  report['passed']=final_pass(report,config['engine_sha256'])
  report['clean_shutdown']=not report.get('error') and not errors and report['engine_sha256_after']==config['engine_sha256'] and report['isolated_engine_sha256_after']==config['engine_sha256']
  write(out/'receipt.json',report);print(f'Run receipt: {out / "receipt.json"}',flush=True)
 return 0 if (report['passed'] if smoke else report.get('stopped_by_signal') and report.get('clean_shutdown')) else 1

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',type=Path,default=Path(__file__).with_name('native-linear-config.json'));ap.add_argument('--prepare-only',action='store_true');ap.add_argument('--download-missing',action='store_true');ap.add_argument('--smoke-test-and-exit',action='store_true');args=ap.parse_args();config=json.loads(args.config.read_text());assert config['host']=='127.0.0.1','This validated profile binds localhost only';prepared=prepare(config,args.download_missing)
 if args.prepare_only:print(json.dumps(prepared,indent=2));return 0
 return run(config,prepared,args.smoke_test_and_exit)
if __name__=='__main__':raise SystemExit(main())
