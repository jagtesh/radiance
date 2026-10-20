#!/usr/bin/env python3
"""Sequential dedicated-GPU HTTP disconnect/recovery experiment; restores services."""
import sys,json,time,subprocess,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent));import bench
root=bench.ROOT;out=root/'experiments/deepinfer/results/device-proposals-cancellation';out.mkdir(parents=True,exist_ok=True)
assert not bench.http('http://127.0.0.1:8000','/health').get('in_flight')
queue=bench.http('http://127.0.0.1:8188','/queue');assert not queue.get('queue_running') and not queue.get('queue_pending')
states={s:bench.state(s) for s in bench.SERVICES};bench.save(out/'host-before.json',bench.metadata());proc=None
try:
 subprocess.run(['systemctl','stop',*bench.SERVICES],check=True);time.sleep(5)
 for variant in ['baseline','device']:
  source=root/f'experiments/deepinfer/results/device-proposals/block-transport-8k-{variant}-r0/invocation.json';inv=json.loads(source.read_text());env=bench.runtime_env();env.update(inv['experiment_env']);env['RADIANCE_HOME']=inv['radiance_home'];bench.save(out/(variant+'-invocation.json'),inv)
  with (out/(variant+'-server.log')).open('w') as log:
   proc=subprocess.Popen(inv['server_argv'],env=env,stdout=log,stderr=subprocess.STDOUT,cwd=root)
   for _ in range(180):
    if proc.poll() is not None:raise RuntimeError('Server exited')
    try:bench.http('http://127.0.0.1:18080','/health');break
    except Exception:time.sleep(1)
   else:raise RuntimeError('Server not ready')
   helper=['python3',str(root/'experiments/deepinfer/cancel_device_proposals.py')]
   command=helper+(['reference','--out',str(out/'reference.json')] if variant=='baseline' else ['run','--reference',str(out/'reference.json'),'--out',str(out/'trials'),'--server-log',str(out/'device-server.log'),'--repeats','5'])
   r=subprocess.run(command,capture_output=True,text=True,timeout=300);(out/(variant+'-helper.log')).write_text(r.stdout+r.stderr);assert r.returncode==0,(variant,r.returncode)
   bench.stop_process(proc);proc=None
finally:
 bench.stop_process(proc)
 for s in reversed(bench.SERVICES):
  if states[s]=='active':subprocess.run(['systemctl','start',s],check=False)
 for _ in range(120):
  try:bench.http('http://127.0.0.1:8000','/health');break
  except Exception:time.sleep(1)
 bench.save(out/'host-after.json',bench.metadata())
