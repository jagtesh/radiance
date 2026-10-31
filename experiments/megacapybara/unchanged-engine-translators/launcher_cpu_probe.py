#!/usr/bin/env python3
"""CPU-only launcher ownership and final-evidence regression checks."""
import argparse,importlib.util,json,socket,subprocess,sys,tempfile,time
from pathlib import Path
spec=importlib.util.spec_from_file_location('native_launcher',Path(__file__).with_name('run_native.py'));module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False);checks=[]
 def check(name,value):
  assert value,name
  checks.append(name)
 with socket.socket() as reservation:
  reservation.bind(('127.0.0.1',0));port=reservation.getsockname()[1];reservation.listen()
  try:module.reject_occupied_port('127.0.0.1',port)
  except OSError:check('occupied_listener_rejected',True)
  else:raise AssertionError('Occupied listener allowed')
 module.reject_occupied_port('127.0.0.1',port);check('released_port_accepted',True)
 code='import socket,sys,time;s=socket.socket();s.bind(("127.0.0.1",0));s.listen();print(s.getsockname()[1],flush=True);time.sleep(30)'
 child=subprocess.Popen([sys.executable,'-c',code],stdout=subprocess.PIPE,text=True)
 try:
  childport=int(child.stdout.readline());owner=module.listener_owner(child.pid,'127.0.0.1',childport)
  check('exact_child_socket_accepted',owner['pid']==child.pid and bool(owner['socket_inodes']))
  try:module.listener_owner(__import__('os').getpid(),'127.0.0.1',childport)
  except module.ForeignListenerError:check('unrelated_process_socket_rejected',True)
  else:raise AssertionError('Foreign listener allowed')
  check('absent_listener_pending',module.listener_owner(child.pid,'127.0.0.1',port) is None)
 finally:child.terminate();child.wait(timeout=5)
 expected='abc';base={'smoke_assertions_passed':True,'engine_sha256_after':expected,'isolated_engine_sha256_after':expected,'watchdog_errors':[]}
 check('complete_clean_evidence_passes',module.final_pass(base,expected))
 for key,value in [('error','Late failure'),('watchdog_errors',['Late watchdog']),('engine_sha256_after','changed'),('isolated_engine_sha256_after','changed'),('smoke_assertions_passed',False)]:
  check('reject_'+key,not module.final_pass(dict(base,**{key:value}),expected))
 with tempfile.TemporaryDirectory() as tmp:
  out=Path(tmp);(out/'tensor').mkdir();(out/'stdout.log').write_text('');(out/'stderr.log').write_text('')
  check('initial_clean_logs',not module.diagnostic_failures(out,1024))
  (out/'stderr.log').write_text('[MC_LAUNCH_ERROR] late rc=801\n');check('post_shutdown_late_launch_detected',bool(module.diagnostic_failures(out,1024)))
  (out/'stderr.log').write_text('[MC_KERNEL_FUNCTION] name=cpu_fixture rc=500\n');check('kernel_function_error_detected',bool(module.diagnostic_failures(out,1024)))
  (out/'stderr.log').write_text('');(out/'tensor'/'firstbad-capture-complete').touch();check('post_shutdown_late_tensor_detected',bool(module.diagnostic_failures(out,1024)))
 result={'passed':True,'gpu_used':False,'cases':len(checks),'checks':checks,'launcher_sha256':module.sha(Path(__file__).with_name('run_native.py'))};(args.out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
