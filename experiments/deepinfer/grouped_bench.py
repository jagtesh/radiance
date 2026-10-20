#!/usr/bin/env python3
"""Sequential logical benchmarks sharing a server only while launch identity is unchanged.

Uses bench.measure unchanged: each logical case warms and resets its prefix cache separately.
Services are restored to their original active states. Trace diagnostics force fresh servers.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('grouped_base_bench', HERE / 'bench.py')
bench = importlib.util.module_from_spec(spec); spec.loader.exec_module(bench)


def launch(case, args, case_out):
    env = {k:v for k,v in bench.runtime_env().items()
           if not k.startswith(('RADIANCE_EXP_', 'RADIANCE_AQL_TRACE_'))}
    env.update(case.get('env', {}))
    binary = HERE/'artifacts/original/radiance' if case.get('binary') == 'original' else Path(args.binary)
    home = HERE/'artifacts/original/radiance_home' if case.get('binary') == 'original' else Path(args.home)
    binary = Path(case.get('binary_path', binary)).resolve()
    home = Path(case.get('home_path', home)).resolve()
    if not binary.is_file() or not home.is_dir(): raise ValueError('Missing binary/home')
    env['RADIANCE_HOME'] = str(home)
    server = [str(binary),'--model',str(ROOT/'models/swift-abliterated/swift-1.5-abliterated-mxfp4-df2.rad'),
        '--tp','1','--max-model-len',str(case.get('max_context',114656)),
        '--kv-cache-dtype','fp8','--max-num-seqs',str(case.get('max_seqs',1)),
        '--max-num-batched-tokens',str(case.get('batch_tokens',2048)),
        '--gpu-headroom-mib',str(case.get('headroom_mib',1024)),
        '--served-model-name','radiance-experiment','--api-key','local',
        '--host','127.0.0.1','--port',str(args.port)] + case.get('flags',[])
    prefix = case.get('prefix_command',[])
    if not isinstance(prefix,list) or any(not isinstance(v,str) or not v for v in prefix):
        raise ValueError('prefix_command must be an argv array')
    prefix = [v.replace('{case_out}',str(case_out)) for v in prefix]
    argv = prefix+server
    # Include the complete effective environment, not only experiment flags. Its contents are
    # hashed for identity and never serialized (ambient credentials must not enter evidence).
    key = hashlib.sha256(json.dumps([argv,sorted(env.items())],sort_keys=True).encode()).hexdigest()
    if case.get('force_fresh_server') or env.get('RADIANCE_AQL_TRACE_PATH'):
        key += ':'+case['id']
    return key,argv,server,prefix,env,binary,home


def port_unused(port):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        s.bind(('127.0.0.1',port))


def wait_ready(proc,base):
    start=time.monotonic()
    for _ in range(180):
        if proc.poll() is not None: raise RuntimeError('Server exited during startup: '+str(proc.returncode))
        try:
            bench.http(base,'/health')
            return time.monotonic()-start
        except Exception:
            time.sleep(1)
    raise RuntimeError('Server startup timed out')


def idle(base):
    health=bench.http(base,'/health')
    stats=bench.http(base,'/stats')
    if health.get('in_flight',0) or stats.get('running',0) or stats.get('waiting',0):
        raise RuntimeError('Candidate has active work between logical cases')


def preserve_partial(path):
    files=[p for p in path.iterdir() if p.name!='superseded-attempts']
    if files:
        dest=path/'superseded-attempts'/str(time.time_ns())
        dest.mkdir(parents=True)
        for p in files: p.rename(dest/p.name)


def components(args,out):
    plugin=Path(args.home).resolve()/'kernels/libr4d.so'
    for native,exe in ((False,args.components),(True,args.native_components)):
        if not exe: continue
        for repeat in range(3):
            cmd=[str(Path(exe).resolve()),str(plugin)] + (['20',str(repeat)] if native else ['248320','17408','200'])
            r=subprocess.run(cmd,env=bench.runtime_env(),capture_output=True,text=True,timeout=120)
            label=('native-sampler' if native else 'kernel-components')+'-'+str(repeat)
            bench.save(out/(label+'.json'),dict(argv=cmd,returncode=r.returncode,
                rows=[json.loads(s) for s in r.stdout.splitlines() if s.startswith('{')],stderr=r.stderr))
            (out/(label+'.jsonl')).write_text(r.stdout)
            if r.returncode: raise RuntimeError('Component fixture failed: '+label)


def suite(args):
    out=Path(args.out).resolve(); out.mkdir(parents=True,exist_ok=True)
    cases=json.loads(Path(args.matrix).read_text())
    snapshot=bench.metadata()
    stamp=str(time.time_ns())
    bench.save(out/('grouped-host-before-'+stamp+'.json'),snapshot)
    if snapshot['services']['comfyui.service']=='active':
        queue=bench.http('http://127.0.0.1:8188','/queue')
        bench.save(out/('grouped-comfy-queue-before-'+stamp+'.json'),queue)
        if queue.get('queue_running') or queue.get('queue_pending'): raise RuntimeError('ComfyUI has queued work')
    if bench.http('http://127.0.0.1:8000','/health').get('in_flight',0):
        raise RuntimeError('Production Radiance has active work')
    port_unused(args.port) # refuse a still-running previous coordinator/candidate before stopping services
    proc=log=None; current=None; group=None; groups=[]; summaries=[]
    base=f'http://127.0.0.1:{args.port}'
    def stop():
        nonlocal proc,log,current,group
        if proc is not None:
            bench.stop_process(proc)
            if group is not None:
                group['stopped_monotonic_ns']=time.monotonic_ns(); group['returncode']=proc.returncode
        if log is not None: log.close()
        proc=log=None; current=None; group=None
    try:
        subprocess.run(['systemctl','stop','comfyui.service','radiance-swift.service'],check=True)
        time.sleep(5)
        components(args,out)
        for sequence,case in enumerate(cases):
            dest=out/case.get('result_group','')/case['id']
            if (dest/'summary.json').exists(): continue
            dest.mkdir(parents=True,exist_ok=True)
            preserve_partial(dest)
            invocation=None; offset=None; end=None
            try:
                key,argv,server,prefix,env,binary,home=launch(case,args,dest)
                if current!=key or proc is None or proc.poll() is not None:
                    stop()
                    group_id=f'{stamp}-{len(groups):02d}'
                    group_dir=out/'groups'/group_id; group_dir.mkdir(parents=True)
                    group=dict(id=group_id,launch_identity_sha256=key,case_ids=[],server_log=str(group_dir/'server.log'),
                        started_monotonic_ns=time.monotonic_ns(),fresh_trace=bool(env.get('RADIANCE_AQL_TRACE_PATH')))
                    groups.append(group)
                    log=(group_dir/'server.log').open('wb',buffering=0)
                    current=key
                    invocation=dict(argv=argv,server_argv=server,prefix_command=prefix,
                        experiment_env=case.get('env',{}),radiance_home=str(home),
                        binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),comfy_state=bench.state('comfyui.service'),
                        group_id=group_id,group_server_log=group['server_log'],model_startup_shared=True)
                    bench.save(dest/'invocation.json',invocation) # startup failures retain a concrete invocation
                    proc=subprocess.Popen(argv,env=env,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
                    group['pid']=proc.pid
                    group['startup_s']=wait_ready(proc,base)
                idle(base)
                group['case_ids'].append(case['id'])
                invocation=dict(argv=argv,server_argv=server,prefix_command=prefix,experiment_env=case.get('env',{}),
                    radiance_home=str(home),binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                    comfy_state=bench.state('comfyui.service'),group_id=group['id'],group_server_log=group['server_log'],
                    group_pid=proc.pid,group_startup_s=group['startup_s'],model_startup_shared=True,
                    logical_case_sequence=sequence,global_phase=case.get('global_phase'),
                    measurement_scope='Per-case bench.measure warmup and prefix reset; model/runtime/tapes stay resident within identical launch group.')
                offset=Path(group['server_log']).stat().st_size
                invocation['case_log_byte_start']=offset
                bench.save(dest/'invocation.json',invocation)
                result=bench.measure(base,case,dest)
                summaries.append(result)
                idle(base)
                if not result.get('ok'): raise RuntimeError('Logical measurement contains failed requests')
            except Exception as exc:
                bench.save(dest/'failure.json',dict(error=str(exc),group_id=group['id'] if group else None))
                print(json.dumps(dict(id=case['id'],ok=False,error=str(exc))),flush=True)
                # A failed measurement/startup cannot contaminate the following logical case.
                if offset is not None and group is not None: end=Path(group['server_log']).stat().st_size
                stop()
            finally:
                if invocation and offset is not None:
                    source=Path(invocation['group_server_log'])
                    if source.exists():
                        end=end if end is not None else source.stat().st_size
                        with source.open('rb') as f:
                            f.seek(offset); (dest/'server.log').write_bytes(f.read(end-offset))
                        invocation['case_log_byte_end']=end
                        bench.save(dest/'invocation.json',invocation)
                elif invocation:
                    source=Path(invocation['group_server_log'])
                    if source.exists(): (dest/'server.log').write_bytes(source.read_bytes())
                bench.save(out/('grouped-groups-'+stamp+'.json'),groups)
    finally:
        stop()
        # Restore only services that were active before this coordinator started; Radiance first.
        for name in reversed(bench.SERVICES):
            if snapshot['services'][name]=='active': subprocess.run(['systemctl','start',name],check=False)
        if snapshot['services']['radiance-swift.service']=='active':
            for _ in range(120):
                try: bench.http('http://127.0.0.1:8000','/health'); break
                except Exception: time.sleep(1)
        bench.save(out/('grouped-host-after-'+stamp+'.json'),bench.metadata())
        bench.save(out/('grouped-summary-'+stamp+'.json'),summaries)
        bench.save(out/('grouped-groups-'+stamp+'.json'),groups)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['suite'])
    p.add_argument('--out',required=True); p.add_argument('--matrix',required=True)
    p.add_argument('--binary',default=str(ROOT/'build/bin/radiance'))
    p.add_argument('--home',default=str(ROOT/'build/radiance_home'))
    p.add_argument('--port',type=int,default=18080)
    p.add_argument('--components'); p.add_argument('--native-components')
    args=p.parse_args()
    def interrupted(signum,frame): raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    suite(args)


if __name__=='__main__': main()
