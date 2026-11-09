#!/usr/bin/env python3
"""Live twelve-agent/image overlap and safe LoRA-growth drain qualification."""
import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from inference_service.dynamic_budget import descendants
from inference_service.gpu_budget import resident_client_memory


def request(url,body=None):
    r=urllib.request.Request(url,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer local'})
    with urllib.request.urlopen(r,timeout=1200) as response:
        data=response.read()
        try:return json.loads(data)
        except ValueError:return data.decode()


def image(model,profile=None,steps=8):
    body={'model':model,'prompt':'A blue ceramic cup on a wooden table beside a green plant in soft window light.','size':'512x512','steps':steps,'seed':416}
    if profile:body['lora_profile']=profile
    started=time.monotonic();result=request('http://127.0.0.1:8000/v1/images/generations',body)
    return {'elapsed_seconds':time.monotonic()-started,'started_monotonic':started,
            'model':model,'profile':profile,'png_bytes':len(base64.b64decode(result['data'][0]['b64_json']))}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scenario',choices=['image-compute','profile-growth'],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--request-offset',type=int,default=0)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    model='qwen-image' if a.scenario=='image-compute' else 'kreation'
    report={'scenario':a.scenario,'warmup':image(model,'base' if model=='kreation' else None,4)}
    samples=[];stop=threading.Event();probe=[]
    def sample():
        while not stop.is_set():
            try:
                state=request('http://127.0.0.1:18518/admin/memory')
                leases=json.loads((ROOT/'build/llama-swap/gpu-budget/leases.json').read_text())
                owners=set()
                for l in leases:
                    if l['kind']=='image':owners.update(descendants(l['pid']))
                samples.append({'monotonic':time.monotonic(),'memory':state,'leases':leases,
                                'image_private_bytes':resident_client_memory('0000:03:00.0',pids=owners)})
                if state.get('draining') and not probe:
                    try:
                        request('http://127.0.0.1:18518/v1/chat/completions',{'model':'radiance-swift','messages':[{'role':'user','content':'Reply ready.'}],'max_tokens':1,'cache_prompt':False})
                        probe.append({'unexpected_admission':True})
                    except urllib.error.HTTPError as exc:
                        probe.append({'status':exc.code,'retry_after':exc.headers.get('Retry-After'),'body':exc.read().decode()})
            except Exception:pass
            stop.wait(.05)
    thread=threading.Thread(target=sample);thread.start()
    with (a.output/'benchmark.log').open('w') as log:
        bench=subprocess.Popen(['python3','scripts/benchmark-text-concurrency.py','--levels','12','--repeats','1','--overhead-guidelines','250','--context-entries','480','--parent-context-entries','3300','--parent-delay-seconds','10','--tokens','512','--request-offset',str(a.request_offset),'--output',str(a.output/'text.json')],cwd=ROOT,stdout=log,stderr=log)
        try:
            time.sleep(24)
            report['image_job']=image(model,'default' if model=='kreation' else None,8 if model=='kreation' else 25)
            bench.wait(timeout=300)
            report['benchmark_returncode']=bench.returncode
            report['text']=json.loads((a.output/'text.json').read_text())
            if a.scenario=='profile-growth':
                policy_path=ROOT/'deploy/llama-swap/gpu-policy.json';original=policy_path.read_text()
                def save_policy(content):
                    temporary=policy_path.with_suffix('.contention.tmp')
                    temporary.write_text(content)
                    temporary.replace(policy_path)
                try:
                    policy=json.loads(original);policy['image_workflows']['kreation']['lora_profiles']['default']={'reservation_mib_override':9000}
                    save_policy(json.dumps(policy,indent=2)+'\n')
                    report['explicit_override_job']=image(model,'default',8)
                    report['override_leases']=json.loads((ROOT/'build/llama-swap/gpu-budget/leases.json').read_text())
                finally:save_policy(original)
                report['restore_base_job']=image(model,'base',8)
        finally:
            if bench.poll() is None:
                bench.terminate();bench.wait(timeout=30)
            stop.set();thread.join()
            report['drain_probes']=probe
            report['observed_draining']=any(x['memory'].get('draining') for x in samples)
            (a.output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
            (a.output/'samples.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in samples))
    report['unload_response']=request('http://127.0.0.1:8000/api/models/unload/'+model,{})
    report['memory_after_release']=request('http://127.0.0.1:18518/admin/memory')
    (a.output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(a.scenario, {k:v for k,v in report['text']['runs'][0].items() if k!='requests'},'draining',report['observed_draining'],flush=True)


if __name__=='__main__':main()
