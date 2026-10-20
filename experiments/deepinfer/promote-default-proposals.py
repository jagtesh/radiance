#!/usr/bin/env python3
"""Promote the validated trace-free default proposal build, with rollback and smoke checks."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time
import bench

root=bench.ROOT
artifact=root/'experiments/deepinfer/artifacts/expanded-release'
out=root/'experiments/deepinfer/results/default-proposals-production'
if out.exists():raise RuntimeError('Preserve prior deployment evidence')
report=json.loads((root/'experiments/deepinfer/results/mxfp4-expanded/expanded-measurements.json').read_text())
assert report['release']['completed_cases']==10 and not report['release']['failed_cases']
assert len(report['release']['comparisons'])==4
assert all(c['paired_requests']==c['exact_paired_requests']==c['draft_count_matches']==4 for c in report['release']['comparisons'].values())
assert report['default_proposals_pilot']['completed_cases']==8 and not report['default_proposals_pilot']['failed_cases']
assert len(report['default_proposals_pilot']['default_proposal_route_proof'])==4
assert all(p['proven'] for p in report['default_proposals_pilot']['default_proposal_route_proof'])
assert json.loads((root/'experiments/deepinfer/results/mxfp4-expanded-native/analysis/measurements.json').read_text())['complete_and_valid']
assert b'RADIANCE_AQL_TRACE_' not in (artifact/'radiance').read_bytes()
assert 'not found' not in subprocess.check_output(['ldd',str(artifact/'radiance')],text=True)
states={s:bench.state(s) for s in bench.SERVICES}
assert not bench.http('http://127.0.0.1:8000','/health').get('in_flight')
q=bench.http('http://127.0.0.1:8188','/queue');assert not q.get('queue_running') and not q.get('queue_pending')
# Inspect only relevant nonsecret switches; never serialize the service environment.
environment=subprocess.check_output(['systemctl','show','radiance-swift.service','--property=Environment','--value'],text=True)
settings=dict(item.split('=',1) for item in shlex.split(environment) if '=' in item)
assert not settings.get('RADIANCE_EXP_BLOCK_DEVICE_PROPOSALS','').startswith('0'),'Service explicitly opts out of default proposals'
assert settings.get('RADIANCE_EXP_MXFP4_GATED')!='1','Experimental matrix fusion must remain disabled in production'
out.mkdir(parents=True);backup=root/'experiments/deepinfer/artifacts/pre-default-proposals';backup.mkdir(parents=True,exist_ok=False)
files=[(artifact/'radiance',root/'build/bin/radiance'),(artifact/'radiance_home/kernels/libr4d.so',root/'build/radiance_home/kernels/libr4d.so'),(artifact/'radiance_home/architectures/qwen35_fp8.so',root/'build/radiance_home/architectures/qwen35_fp8.so')]
result={'deployed':False,'states_before':states,'files':[]};changed=[]
try:
    subprocess.run(['systemctl','stop',*bench.SERVICES],check=True)
    native=subprocess.run([str(root/'build-deepinfer/tests/device_test')],env=bench.runtime_env(),capture_output=True,text=True,timeout=180)
    (out/'native-device-tests.log').write_text(native.stdout+native.stderr)
    result['native_device_tests_returncode']=native.returncode
    assert native.returncode==0,'Native device regressions failed'
    for source,dest in files:
        old=backup/dest.name;shutil.copy2(dest,old);temporary=dest.with_name(dest.name+'.proposal-new');shutil.copy2(source,temporary);os.replace(temporary,dest);changed.append((dest,old))
        result['files'].append({'path':str(dest),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'rollback':str(old)})
    subprocess.run(['systemctl','start','radiance-swift.service'],check=True)
    for _ in range(180):
        try:result['radiance_health']=bench.http('http://127.0.0.1:8000','/health');break
        except Exception:time.sleep(1)
    else:raise RuntimeError('New service did not become healthy')
    base='http://127.0.0.1:8000';prompt=bench.workload(base,'code',8192,'default-proposal-production')
    body=dict(prompt=prompt,n_predict=64,temperature=.6,seed=42,ignore_eos=True,stream=True,top_k=40,top_p=.9,cache_prompt=True)
    requests=[bench.request(base,body,'production-cold',0),bench.request(base,body,'production-warm',1)]
    assert all(r['ok'] and r['tokens'] for r in requests),requests
    assert requests[0]['tokens']==requests[1]['tokens'],'Warm cached conversation changed output'
    assert requests[1]['timings'].get('cache_n',0)>0,'Warm conversation did not reuse its prefix'
    schema={'type':'object','properties':{'answer':{'type':'string'}},'required':['answer'],'additionalProperties':False}
    grammar=bench.request(base,dict(body,prompt='Return a JSON object with a short answer about GPU caching.',n_predict=64,ignore_eos=False,json_schema=schema),'production-grammar',2)
    assert grammar['ok'] and bench.validate_benchmark_schema(json.loads(grammar['output_text']),schema)
    requests.append(grammar);bench.save(out/'smoke-requests.json',requests)
    result.update(deployed=True,default_proposals=True,trace_compiled_out=True,mxfp4_experimental_enabled=False,warm_tokens_exact=True,warm_cached_tokens=requests[1]['timings']['cache_n'],grammar_valid=True)
except BaseException as exc:
    result['error']=str(exc);subprocess.run(['systemctl','stop','radiance-swift.service'],check=False)
    for dest,old in changed:shutil.copy2(old,dest)
    result['rolled_back']=True
    raise
finally:
    for name in reversed(bench.SERVICES):
        if states[name]=='active':subprocess.run(['systemctl','start',name],check=False)
    for _ in range(120):
        try:result['radiance_health_after']=bench.http('http://127.0.0.1:8000','/health');break
        except Exception:time.sleep(1)
    for _ in range(60):
        try:result['comfy_queue_after']=bench.http('http://127.0.0.1:8188','/queue');break
        except Exception:time.sleep(1)
    result['services_after']={s:bench.state(s) for s in bench.SERVICES};bench.save(out/'deployment.json',result)
print(json.dumps(result))
