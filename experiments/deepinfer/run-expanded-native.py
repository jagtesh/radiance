#!/usr/bin/env python3
"""Exclusive-GPU actual target/drafter weight comparison with service restoration."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import time
import bench

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--artifact',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--layers',type=int,default=64)
p.add_argument('--repeats',type=int,default=3)
p.add_argument('--replays',type=int,default=20)
a=p.parse_args();out=a.out.resolve();artifact=a.artifact.resolve()
if out.exists():raise RuntimeError('Choose a new evidence directory')
out.mkdir(parents=True)
states={s:bench.state(s) for s in bench.SERVICES};bench.save(out/'host-before.json',bench.metadata())
assert not bench.http('http://127.0.0.1:8000','/health').get('in_flight')
q=bench.http('http://127.0.0.1:8188','/queue');assert not q.get('queue_running') and not q.get('queue_pending')
try:
    subprocess.run(['systemctl','stop',*bench.SERVICES],check=True);time.sleep(5)
    for repeat in range(a.repeats):
        plugin=artifact/'radiance_home/kernels/libr4d.so'
        cmd=[str(artifact/'rad-native-mxfp4'),str(plugin),str(bench.ROOT/'models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad'),str(a.layers),str(a.replays),'--dual','--include-draft']
        env=bench.runtime_env();env['RADIANCE_MXFP4_FIXTURE_ORDER']=str(repeat%3)
        run=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=600)
        (out/f'native-{repeat}.jsonl').write_text(run.stdout);(out/f'native-{repeat}.stderr').write_text(run.stderr)
        bench.save(out/f'native-{repeat}-invocation.json',dict(argv=cmd,returncode=run.returncode,fixture_order=repeat%3,binary_sha256=hashlib.sha256(Path(cmd[0]).read_bytes()).hexdigest(),plugin_sha256=hashlib.sha256(plugin.read_bytes()).hexdigest(),gpu_before_after=bench.gpu_telemetry()))
        print({'repeat':repeat,'returncode':run.returncode},flush=True)
        assert run.returncode==0,'Native parity/device failure; do not run this candidate in serving tests'
finally:
    for s in reversed(bench.SERVICES):
        if states[s]=='active':subprocess.run(['systemctl','start',s],check=False)
    for _ in range(120):
        try:bench.http('http://127.0.0.1:8000','/health');break
        except Exception:time.sleep(1)
    bench.save(out/'host-after.json',bench.metadata())
