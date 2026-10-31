#!/usr/bin/env python3
"""CPU end-to-end launcher cleanup test using a local HTTP stand-in, never CUDA."""
import argparse,importlib.util,json,os,shutil,socket,tempfile
from pathlib import Path
spec=importlib.util.spec_from_file_location('native_launcher',Path(__file__).with_name('run_native.py'));launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False);records=[]
 with tempfile.TemporaryDirectory() as tmp:
  root=Path(tmp);engine=root/'mock';shutil.copy2(Path(__file__).with_name('launcher_mock_server.py'),engine);engine.chmod(0o755);(root/'settings.json').write_text('{}')
  for late in (False,True):
   state=root/str(late);state.mkdir()
   with socket.socket() as reservation:reservation.bind(('127.0.0.1',0));port=reservation.getsockname()[1]
   config={'engine_sha256':launcher.sha(engine),'profile':'CPU mock only','trace_enabled':False,'context':1024,'host':'127.0.0.1','port':port,'minimum_available_gib':0,'maximum_log_bytes':1048576,'observer_enabled':False,'gpu_lock':str(root/'cpu-only-test.lock'),'startup_timeout_seconds':10}
   prepared={'state':str(state),'engine':str(engine),'runtime':str(root),'rocm':str(root),'audit':'','overrides':str(root),'target':str(root/'unused'),'drafter':str(root/'unused')}
   os.environ['LAUNCHER_MOCK_LATE_FAILURE']=str(int(late));rc=launcher.run(config,prepared,True);receipt=next((state/'runs').glob('*/receipt.json'));report=json.loads(receipt.read_text());assert rc==(1 if late else 0);assert report['passed'] is (not late);assert report['smoke_assertions_passed'];assert report.get('watchdog_errors') if late else not report.get('watchdog_errors')
   saved=args.out/('late-error' if late else 'clean');saved.mkdir();shutil.copy2(receipt,saved/'receipt.json');shutil.copy2(receipt.parent/'stderr.log',saved/'stderr.log');records.append({'late_error':late,'returncode':rc,'passed':report['passed']})
  os.environ.pop('LAUNCHER_MOCK_LATE_FAILURE',None)
 result={'passed':True,'gpu_used':False,'cases':records,'launcher_sha256':launcher.sha(Path(__file__).with_name('run_native.py'))};(args.out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
