#!/usr/bin/env python3
"""Exact original CUDArt error-write attribution under a hardware breakpoint.

Only a debugger's initial main breakpoint and hardware observation are used;
original on-disk executable/model bytes remain unchanged. Stops at the first
runtime801 decision, before its TLS store, and preserves the caller stack.
"""
import argparse,hashlib,json,fcntl,os,signal,subprocess,time,shutil,threading,urllib.request,urllib.error,re
from pathlib import Path
from probe import ENGINE,EXPECTED,sha
from run_native import reject_occupied_port,listener_owner

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--warmup-context',type=int,choices=(1024,));ap.add_argument('--seconds',type=int,default=600);ap.add_argument('--audit',type=Path);ap.add_argument('--copy-rows',action='store_true');ap.add_argument('--api-tests',action='store_true');ap.add_argument('--no-speculation',action='store_true');ap.add_argument('--accepted-token-observer',action='store_true');ap.add_argument('--request-timeout',type=int,default=600);ap.add_argument('--context',type=int,default=1024);ap.add_argument('--draft-tree',type=int);ap.add_argument('--draft-len',type=int);ap.add_argument('--ptx-override-dir',type=Path);ap.add_argument('--forest-audit',action='store_true');ap.add_argument('--native-env',action='append',default=[]);ap.add_argument('--long-tests',action='store_true');ap.add_argument('--long-phase',choices=('code-greedy','thinking-sampled'),action='append');ap.add_argument('--progress-watchdog',action='store_true');ap.add_argument('--long-max-tokens',type=int,choices=(32,64,128),default=64);a=ap.parse_args();a.out.mkdir(exist_ok=False,parents=True);out=a.out.resolve()
 source=json.loads(Path('experiments/megacapybara/results/20261031-unchanged-engine-linear-dflash-v19/receipt.json').read_text());runroot=Path('/tmp/mc-unchanged-translators/runroots')/out.name;runroot.mkdir(exist_ok=False)
 executable=runroot/'megacapybara';shutil.copy2(ENGINE,executable);shutil.copy2(ENGINE.parent/'settings.json',runroot/'settings.json');assert sha(ENGINE)==sha(executable)==EXPECTED
 command=source['command'].copy();command[0]=str(executable);command[command.index('--max-context')+1]=str(a.context)
 if a.draft_tree is not None:command[command.index('--draft-tree')+1]=str(a.draft_tree)
 if a.draft_len is not None:command[command.index('--draft-len')+1]=str(a.draft_len)
 if a.no_speculation:
  for option in ('--drafter','--speculator'):
   if option in command:at=command.index(option);del command[at:at+2]
  command.append('--no-speculation')
 env=os.environ.copy();env.update(source['environment_overrides']);env.pop('MEGACAPYBARA_DN_VERIFY_SEQ',None);env['MEGACAPYBARA_PREFILL_CHUNK']='16';
 if a.audit:env['LD_AUDIT']=str(a.audit.resolve())
 if a.copy_rows:env['MC_COPY2D_ROWS']='1'
 if a.ptx_override_dir:env['MC_PTX_OVERRIDE_DIR']=str(a.ptx_override_dir.resolve())
 if a.forest_audit:env['MC_FOREST_AUDIT']='1'
 for assignment in a.native_env:
  key,value=assignment.split('=',1);assert key.startswith('MEGACAPYBARA_');env[key]=value
 env['XDG_CACHE_HOME']=str(runroot/'compiler-cache');env['ZLUDA_LOG_DIR']=str(runroot/'zluda-log');env['MC_TENSOR_SENTINEL']=str(runroot/'observer-enabled');env['MC_TENSOR_OUTPUT_DIR']=str(out/'tensor');(out/'tensor').mkdir()
 script=out/'native-error.gdb';script.write_text('''set pagination off
set confirm off
set debuginfod enabled off
start
python
import gdb,json
from pathlib import Path
Path('''+repr(str(out/'native-pid.json'))+''').write_text(json.dumps({'native_pid':gdb.selected_inferior().pid})+chr(10))
end
set $image_base = (unsigned long)&cudaGetLastError - 0x4da680
hbreak *($image_base + 0x4d09f0) if $esi == 801
commands
silent
printf "MC_EXACT_CUDART_801 pc=%p state=%p code=%u\\n", $pc, $rdi, $esi
bt 30
python
frames=[]
f=gdb.newest_frame()
while f and len(frames)<30:
 frames.append({'name':f.name(),'pc':int(f.pc())})
 f=f.older()
Path('''+repr(str(out/'first-cudart-801.json'))+''').write_text(json.dumps({'native_pid':gdb.selected_inferior().pid,'thread':gdb.selected_thread().num,'code':int(gdb.parse_and_eval('$esi')),'state':int(gdb.parse_and_eval('$rdi')),'frames':frames},indent=2)+chr(10))
end
quit
end
continue
''')
 if a.progress_watchdog:
  progress=''
  for address,label in ((0x10af43,'prefill_chunk'),(0xddda0,'note_round')):
   progress+='hbreak *($image_base + '+hex(address)+')\ncommands\nsilent\npython\nimport time\n'
   progress+="with Path("+repr(str(out/'native-progress.jsonl'))+").open('a') as f:f.write(json.dumps({'kind':"+repr(label)+",'monotonic':time.monotonic(),'rows':int(gdb.parse_and_eval('$ebx')) if "+repr(label)+"=='prefill_chunk' else None,'end':int(gdb.parse_and_eval('$r12d')) if "+repr(label)+"=='prefill_chunk' else None})+chr(10))\nend\ncontinue\nend\n"
  if a.forest_audit or a.accepted_token_observer:
   if a.warmup_context:
    progress+='hbreak *($image_base + 0xb08dd)\ncommands\nsilent\nMC_WARMUP_ADAPTER\ncontinue\nend\n'
   else:
    progress+='hbreak *($image_base + 0xfcad0)\ncommands\nsilent\npython\n'
    progress+="engine=int(gdb.parse_and_eval('$rdi')); memory=gdb.selected_inferior().read_memory(engine+0x3a98,8).tobytes(); Path("+repr(str(out/'first-round-tree-host-route.json'))+").write_text(json.dumps({'route':'Engine::round_tree','original_address':'0xfcad0','requested_draft_len':int.from_bytes(memory[:4],'little',signed=True),'tree_budget':int.from_bytes(memory[4:],'little',signed=True)},indent=2)+chr(10))\nend\ndisable $_hit_bpnum\ncontinue\nend\n"
  original=script.read_text();assert original.endswith('continue\n');script.write_text(original[:-len('continue\n')]+progress+'continue\n')
 if a.accepted_token_observer:
  assert a.progress_watchdog,'Accepted-token observer needs the bounded hardware-watch configuration'
  observer_source=Path(__file__).with_name('gdb_token_observer.py').resolve();saved=out/'gdb-token-observer-source.py';saved.write_text(observer_source.read_text());config={'output':str(out),'executable_sha256':EXPECTED,'replace_location':'(unsigned long)$image_base + 0xfcad0','handle_location':'*($image_base + 0xfa820)','engine_fields':True}
  install='python\nnamespace={}\nexec(compile('+repr(saved.read_text())+', '+repr(str(saved))+', "exec"), namespace)\nnamespace["install"]('+repr(config)+')\nend\n'
  if a.warmup_context:
   assert a.context==4096 and a.no_speculation,'Warmup shortening is only validated for the same-Tiny target-only4096 control'
   adapter=Path(__file__).with_name('gdb_warmup_override.py');adapter_saved=out/'gdb-warmup-override-source.py';adapter_saved.write_text(adapter.read_text())
   warmup_config={'output':str(out),'original_context':4096,'warmup_context':a.warmup_context,'override_location':'$image_base + 0xb08dd','original_site':'0xb08dd','site_bytes':'89c5448da070feffff81edc80000004181fcf71100007e0b','engine_expr':'*(unsigned long long*)($rsp+0x60)','settings_expr':'*(unsigned long long*)($rsp+0x88)','settings_context_offset':0x118,'engine_bytes':0x40c9,'after_forget_location':'*($image_base + 0xb0cc5)','forget_replace_location':'$image_base + 0xb0cc5','original_forget_return_site':'0xb0cc5','forget_call_bytes':'e8ab2e0300','token_source':str(saved),'token_config':config}
   adapted='python\nnamespace={}\nexec(compile('+repr(adapter_saved.read_text())+', '+repr(str(adapter_saved))+', "exec"), namespace)\nnamespace["apply"]('+repr(warmup_config)+')\nend\n'
   original=script.read_text();assert original.count('MC_WARMUP_ADAPTER')==1;script.write_text(original.replace('MC_WARMUP_ADAPTER\n',adapted))
  else:
   original=script.read_text();assert original.endswith('continue\n');script.write_text(original[:-len('continue\n')]+install+'continue\n')
 if a.warmup_context:assert a.accepted_token_observer and a.progress_watchdog

 report=dict(scope=('Native target-only greedy control with an explicit one-time local EAX warmup-length override and record-only accepted-token observer. Native code bytes/checkpoints remain unchanged; this is modified warmup execution, not original execution parity.' if a.warmup_context else __doc__),warmup_context_override_requested=a.warmup_context,api_tests_requested=a.api_tests,throughput_valid=False,passed=False,engine_sha256=EXPECTED,command=command,environment_overrides={k:v for k,v in env.items() if k.startswith(('MEGACAPYBARA_','MC_','LD_','ZLUDA_','XDG_'))},maximum_seconds=a.seconds,reference_model_receipt='20261031-unchanged-engine-linear-dflash-v19/receipt.json',actual_inference=False,audit_sha256=sha(Path(env['LD_AUDIT'])))
 api_done=threading.Event();api_thread=None
 def request(path,body=None,timeout=2):
  pidfile=out/'native-pid.json'
  if not pidfile.exists():raise ConnectionRefusedError('Native PID not available yet')
  owner=listener_owner(json.loads(pidfile.read_text())['native_pid'],'127.0.0.1',18948)
  if owner is None:raise ConnectionRefusedError('Native child has no owned listening socket yet')
  (out/'api-listener-owner.json').write_text(json.dumps(owner,indent=2)+'\n')
  data=json.dumps(body).encode() if body is not None else None
  req=urllib.request.Request('http://127.0.0.1:18948'+path,data=data,headers={'Content-Type':'application/json'})
  with urllib.request.urlopen(req,timeout=timeout) as response:return json.load(response)
 def run_api_tests(models):
  try:
   (out/'models.json').write_text(json.dumps(models,indent=2)+'\n')
   def stats(label):
    try:result={'available':True,'response':request('/stats')}
    except Exception as error:result={'available':False,'error':str(error)}
    (out/('stats-'+label+'.json')).write_text(json.dumps(result,indent=2)+'\n')
   stats('before-hello');model=models['data'][0]['id']
   for label,prompt,cap in [('hello','Reply with exactly HELLO and no other text.',16),('json','Compute 17 + 25. Return a JSON object with one key named answer and the integer result. Return only JSON.',32)]:
    body=dict(model=model,messages=[dict(role='user',content=prompt)],max_tokens=cap,temperature=0,seed=42,stream=False,reasoning_effort='none',chat_template_kwargs=dict(enable_thinking=False))
    report['actual_inference_attempted']=True
    (out/(label+'-request.json')).write_text(json.dumps(body,indent=2)+'\n');before=time.monotonic();result=request('/v1/chat/completions',body,a.request_timeout)
    (out/(label+'-response.json')).write_text(json.dumps(result,indent=2)+'\n')
    choice=result['choices'][0];text=choice['message'].get('content','') or '';passed=(text.strip().rstrip('!.').upper()=='HELLO') if label=='hello' else json.loads(text)=={'answer':42}
    passed=passed and choice.get('finish_reason')=='stop'
    report[label]=dict(passed=passed,elapsed_client_seconds=time.monotonic()-before,usage=result.get('usage'),finish_reason=choice.get('finish_reason'),throughput_valid=False)
    stats('after-'+label)
    if not passed:raise RuntimeError(label+' correctness/normal-stop gate failed')
   report['actual_inference']=True
   if a.long_tests:
    report['long_cases']={}
    for label in (a.long_phase or ('code-greedy','thinking-sampled')):
     fixture=Path('experiments/megacapybara/results/20261030-production/live-retry')/label
     # Resolve against original workspace, since subprocess cwd differs only for native.
     original=json.loads((fixture/'request.json').read_text());body=dict(original);source_hash=hashlib.sha256(json.dumps(original,sort_keys=True).encode()).hexdigest();body['model']=model;body['max_tokens']=a.long_max_tokens
     case=out/label;case.mkdir();(case/'source-request.json').write_text(json.dumps(original,indent=2)+'\n');(case/'request.json').write_text(json.dumps(body,indent=2)+'\n')
     before=time.monotonic();result=request('/v1/chat/completions',body,a.request_timeout);(case/'response.json').write_text(json.dumps(result,indent=2)+'\n');choice=result['choices'][0];usage=result.get('usage',{});passed=choice.get('finish_reason') in ('length','stop') and usage.get('completion_tokens',0)>0
     value=dict(passed=passed,elapsed_client_seconds=time.monotonic()-before,usage=usage,finish_reason=choice.get('finish_reason'),source_request_sha256=source_hash,source_max_tokens=original.get('max_tokens'),requested_max_tokens=a.long_max_tokens,same_prompt_and_sampling=True,throughput_valid=False,scope='Original heldout prompt with explicitly capped output; not a full1024-token benchmark or completed-task quality gate')
     (case/'result.json').write_text(json.dumps(value,indent=2)+'\n');report['long_cases'][label]=value;stats('after-'+label)
     if not passed:raise RuntimeError(label+' long-prompt generation gate failed')
  except Exception as error:report['api_error']=type(error).__name__+': '+str(error)
  finally:api_done.set()
 (out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
 with open('/tmp/radiance-gpu-experiments.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  reject_occupied_port('127.0.0.1',18948)
  stdout=(out/'stdout.log').open('wb');stderr=(out/'stderr.log').open('wb');started=time.monotonic();child=subprocess.Popen(['gdb','-q','-batch','-x',str(script),'--args']+command,cwd=runroot,env=env,stdout=stdout,stderr=stderr,start_new_session=True);stdout.close();stderr.close()
  try:
   while child.poll() is None:
    if time.monotonic()-started>a.seconds:report['stop_reason']='bounded deadline';break
    info=Path('/proc/meminfo').read_text();available=int(next(v.split()[1] for v in info.splitlines() if v.startswith('MemAvailable:')))*1024
    if available<4*1024**3:report['stop_reason']='memory floor';break
    if ('0 of '+str((a.warmup_context or a.context)-400)+' prompt tokens reused').encode() in (out/'stdout.log').read_bytes():Path(env['MC_TENSOR_SENTINEL']).touch()
    if a.api_tests and api_thread is None:
     try:models=request('/v1/models')
     except (OSError,ValueError,urllib.error.HTTPError):models=None
     if models:
      report['startup_seconds']=time.monotonic()-started;Path(env['MC_TENSOR_SENTINEL']).touch();api_thread=threading.Thread(target=run_api_tests,args=(models,),daemon=True);api_thread.start()
    if (out/'warmup-override-error.json').exists() or (out/'token-observer-error.json').exists():report['stop_reason']='debugger observer/adapter failure';break
    if api_done.is_set():report['stop_reason']='API gates finished';break
    progress_file=out/'native-progress.jsonl'
    progress_files=[path for path in (progress_file,out/'accepted-tokens.jsonl') if path.exists()]
    if a.progress_watchdog and progress_files and time.time()-max(path.stat().st_mtime for path in progress_files)>120:report['stop_reason']='120s native host/token progress stagnation';break
    logs=(out/'stderr.log').read_text(errors='replace')
    if list((out/'tensor').glob('*capture-complete')):report['stop_reason']='first bad tensor capture complete';break
    if re.search(r'\[MC_(?:FUSED_SEQUENCE|ATTN_COMPACT).*unsupported|\[MC_KERNEL_(?:LOOKUP|FUNCTION)\].*rc=[1-9]|\[MC_LAUNCH_ERROR\]',logs):report['stop_reason']='real kernel/adapter contract failure';break
    if b'GPU step failed' in (out/'stderr.log').read_bytes():report['stop_reason']='NativeGPUerror without matching instrumented TLS call';break
    time.sleep(.5)
  finally:
   if child.poll() is None:
    os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=2)
    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=5)
   native_file=out/'native-pid.json'
   if native_file.exists():
    pid=json.loads(native_file.read_text())['native_pid']
    try:
     if Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')[0].decode()==str(executable):os.kill(pid,signal.SIGKILL)
    except (FileNotFoundError,ProcessLookupError):pass
   final_logs=(out/'stderr.log').read_text(errors='replace')
   final_failure=bool(list((out/'tensor').glob('*capture-complete')) or re.search(r'\[MC_(?:FUSED_SEQUENCE|ATTN_COMPACT).*unsupported|\[MC_KERNEL_(?:LOOKUP|FUNCTION)\].*rc=[1-9]|\[MC_LAUNCH_ERROR\]|GPU step failed',final_logs))
   report['final_runtime_failure_scan']=final_failure
   warmup_ok=not a.warmup_context or ((out/'warmup-override.json').exists() and json.loads((out/'warmup-override.json').read_text()).get('normal_forget_completed') is True and not(out/'warmup-override-error.json').exists())
   report['warmup_control_completed']=warmup_ok
   report.update(returncode=child.returncode,elapsed_seconds=time.monotonic()-started,passed=(bool(report.get('actual_inference')) and not report.get('api_error') and not final_failure and warmup_ok and not(out/'token-observer-error.json').exists() and report.get('stop_reason')=='API gates finished' and not(out/'first-cudart-801.json').exists() if a.api_tests else (out/'first-cudart-801.json').exists()),runtime801_caught=(out/'first-cudart-801.json').exists(),engine_sha256_after=sha(ENGINE),isolated_engine_sha256_after=sha(executable));assert report['engine_sha256_after']==report['isolated_engine_sha256_after']==EXPECTED
   (out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:report.get(k) for k in ('passed','elapsed_seconds','stop_reason','returncode')}),flush=True)
if __name__=='__main__':main()
