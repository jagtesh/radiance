#!/usr/bin/env python3
"""Read-only audit counters during one exact native diagnostic; stop on120s stagnation."""
import argparse,json,os,re,signal,subprocess,time
from pathlib import Path
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pid',required=True,type=int);ap.add_argument('--executable',required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seconds',type=int,default=1800);args=ap.parse_args()
args.out.mkdir(parents=True,exist_ok=True);started=last_changed=time.monotonic();last=None;sample=0
while time.monotonic()-started<args.seconds:
    try:cmd=Path(f'/proc/{args.pid}/cmdline').read_bytes().split(b'\0')[0].decode()
    except (FileNotFoundError,PermissionError):break
    if cmd!=args.executable:break
    sample+=1
    gdb=['gdb','-q','-batch','-p',str(args.pid),'-ex','set pagination off','-ex','set debuginfod enabled off',
         '-ex','printf "MC_PROGRESS=%llu,%llu,%llu,%llu\\n", *(unsigned long long*)&fused_sequences, *(unsigned long long*)&fused_tokens, *(unsigned long long*)&scans, *(unsigned long long*)&nonfinite',
         '-ex','detach','-ex','quit']
    try:r=subprocess.run(gdb,capture_output=True,text=True,timeout=15);output=r.stdout+'\n'+r.stderr
    except subprocess.TimeoutExpired as e:output='GDB timed out: '+str(e)
    (args.out/f'progress-{sample:03d}.gdb.log').write_text(output)
    match=re.search(r'MC_PROGRESS=(\d+),(\d+),(\d+),(\d+)',output);counters=tuple(map(int,match.groups())) if match else None
    if counters and counters!=last:last_changed=time.monotonic();last=counters
    elapsed=time.monotonic()-started;stagnant=time.monotonic()-last_changed
    gpu=[int(p.read_text()) for p in Path('/sys/class/drm').glob('card*/device/gpu_busy_percent')]
    row=dict(sample=sample,elapsed_seconds=elapsed,counters=counters,gpu_busy_percent=gpu,stagnant_seconds=stagnant)
    with (args.out/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)
    if stagnant>=120:
        (args.out/'terminated-stagnation.json').write_text(json.dumps(row)+'\n')
        os.killpg(args.pid,signal.SIGTERM);break
    time.sleep(30)
