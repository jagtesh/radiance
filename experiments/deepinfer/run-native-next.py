import sys, json, subprocess, hashlib, time, os, argparse
from pathlib import Path
sys.path.insert(0,'experiments/deepinfer')
import bench
parser=argparse.ArgumentParser();parser.add_argument('--out',default='experiments/deepinfer/results/native-next');parser.add_argument('--artifact',default='experiments/deepinfer/artifacts/sampler-final');parser.add_argument('--sweep',action='store_true');args=parser.parse_args()
root=Path('/opt/radiance');out=(root/args.out).resolve();assert not out.exists(),'Preserve prior evidence by choosing a new output directory';out.mkdir(parents=True)
services={s:bench.state(s) for s in bench.SERVICES};bench.save(out/'host-before.json',bench.metadata())
assert not bench.http('http://127.0.0.1:8000','/health').get('in_flight')
q=bench.http('http://127.0.0.1:8188','/queue');assert not q.get('queue_running') and not q.get('queue_pending')
artifact=(root/args.artifact).resolve();plugin=artifact/'radiance_home/kernels/libr4d.so'
try:
 subprocess.run(['systemctl','stop',*bench.SERVICES],check=True);time.sleep(5)
 for cap,label in [(128,'completion-fixture'),(1,'completion-overflow')]:
  trace=out/(label+'.json');env=bench.runtime_env();env.update(RADIANCE_AQL_TRACE_PATH=str(trace),RADIANCE_AQL_TRACE_CAP=str(cap))
  cmd=[str(root/'build-deepinfer/tests/device_test')]
  r=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=180)
  (out/(label+'.log')).write_text(r.stdout+r.stderr)
  bench.save(out/(label+'-invocation.json'),{'argv':cmd,'returncode':r.returncode,'binary_sha256':hashlib.sha256(Path(cmd[0]).read_bytes()).hexdigest()})
  assert r.returncode==0,(label,r.returncode)
  subprocess.run(['python3','experiments/deepinfer/summarize-completion-trace.py',str(trace),'--output',str(out/(label+'-summary.json'))],check=True)
  summary=json.loads((out/(label+'-summary.json')).read_text())
  assert summary['fixture_coverage_valid'] if cap==128 else not summary['source_valid']
 for repeat in range(3):
  cmd=[str(artifact/'rad-native-mxfp4'),str(plugin),str(root/'models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad'),'4','20']+(['--sweep'] if args.sweep else [])
  fixture_env=bench.runtime_env();fixture_env['RADIANCE_MXFP4_FIXTURE_ORDER']=str(repeat)
  r=subprocess.run(cmd,env=fixture_env,capture_output=True,text=True,timeout=300)
  (out/f'mxfp4-{repeat}.jsonl').write_text(r.stdout);(out/f'mxfp4-{repeat}.stderr').write_text(r.stderr)
  bench.save(out/f'mxfp4-{repeat}-invocation.json',{'argv':cmd,'fixture_order':repeat,'returncode':r.returncode,'binary_sha256':hashlib.sha256(Path(cmd[0]).read_bytes()).hexdigest(),'plugin_sha256':hashlib.sha256(plugin.read_bytes()).hexdigest()})
  print('mxfp4',repeat,r.returncode,flush=True)
  assert r.returncode==0,'MXFP4 correctness failed; serving experiment must not run'
finally:
 for s in reversed(bench.SERVICES):
  if services[s]=='active':subprocess.run(['systemctl','start',s],check=False)
 for _ in range(120):
  try:bench.http('http://127.0.0.1:8000','/health');break
  except Exception:time.sleep(1)
 bench.save(out/'host-after.json',bench.metadata())
