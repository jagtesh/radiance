#!/usr/bin/env python3
"""Isolated precision/prototype build: unprofiled serving, then separate op timing.

Historical production requests/results are reused; production is NOT rerun.
Optional reconstructed selector/verifier overrides are explicit and route-checked.
All GPU work is serial under one lock.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from diagnostic_window import ready
from edge_batch_window import behavior_checks,stop_child
from run import Client,LOCK,ROOT,idle,measure,sha256,snapshot,write_json

BUILD=ROOT/'build/mcproto-integration'
HISTORY=ROOT/'experiments/megacapybara/results/20261030-production/live-retry'
CASES=('code-greedy','thinking-sampled')


def profile_rows(path):
    # Cumulative tables are printed periodically and on shutdown. Use only the
    # final complete dump, never sum repeated snapshots of the same counters.
    raw=path.read_text(errors='replace')
    tail=raw.rsplit('per-op timing, rank ',1)[-1]
    rows=[]
    pattern=r'^\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(dev|host)\s+(?:-|[\d.]+)\s+([\d.]+)\s+(\S+)\s+(.*)$'
    for line in tail.splitlines():
        match=re.match(pattern,line)
        if not match:continue
        calls,total,per_call,site,wait,op,geometry=match.groups()
        if op.startswith('sample_') or op in ('dflash_select_coupled','dflash_couple_verify','dflash_block_verify','gemm_nt_bf16_f32'):
            rows.append({'op':op,'calls':int(calls),'total_ms':float(total),'us_per_call':float(per_call),
                         'site':site,'wait_us_per_call':float(wait),'geometry':geometry})
    if not rows:raise RuntimeError('no sampler rows in final op profile')
    return {'rows':rows,'selected_total_ms':sum(r['total_ms'] for r in rows),
            'caveat':'Instrumented device timings include prefill/short-tail calls; do not use profiled request TPS as serving throughput.'}


def start(out,port,profile=False,kernels='libr4d,spechub,libref',block_verify=False):
    out.mkdir(parents=True,exist_ok=False)
    p=json.loads((ROOT/'deploy/llama-swap/profiles/radiance-swift-with-critic.json').read_text())
    command=[s.replace('{root}',str(ROOT)).replace('{port}',str(port)) for s in p['command']]
    command[0]=str(BUILD/'bin/radiance')
    assert command[command.index('--kernels')+1]=='libr4d,spechub,libref','unexpected kernel hierarchy'
    command[command.index('--kernels')+1]=kernels
    if profile:command.append('--profile-ops')
    # Do not inherit exploratory overrides into a precision-only comparison.
    env={k:v for k,v in os.environ.items() if not k.startswith(('RADIANCE_EXP_','RADIANCE_DEBUG_','RADIANCE_MCPROTO_'))}
    env.update(RADIANCE_HOME=str(BUILD/'radiance_home'),LD_LIBRARY_PATH='/opt/rocm/core-10.0/lib',
               RADIANCE_PROFILE_EVERY='1000000')
    if block_verify:env['RADIANCE_EXP_MC_BLOCK_VERIFY']='1'
    write_json(out/'launch.json',{'command':command,'profile_ops':profile,
        'kernel_hierarchy':kernels,
        'block_verify':block_verify,
        'binary_sha256':sha256(command[0]),'libr4d_sha256':sha256(BUILD/'radiance_home/kernels/libr4d.so'),
        'spechub_sha256':sha256(BUILD/'radiance_home/kernels/spechub.so'),
        'kernel_sha256':{k:sha256(BUILD/f'radiance_home/kernels/{k}.so') for k in kernels.split(',')}})
    stdout=(out/'stdout.log').open('w');stderr=(out/'stderr.log').open('w')
    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stdout,stderr=stderr,start_new_session=True)
    stdout.close();stderr.close()
    return child,Client(f'http://127.0.0.1:{port}')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--port',default=18559,type=int)
    ap.add_argument('--kernels',default='libr4d,spechub,libref',choices=('libr4d,spechub,libref','mcselector,libr4d,spechub,libref','mcselector_full,libr4d,spechub,libref','mcproto,libr4d,spechub,libref','mcproto_full,libr4d,spechub,libref','mcblock,libr4d,spechub,libref'))
    ap.add_argument('--block-verify',action='store_true',help='Use explicit block commit; requires mcblock hierarchy')
    ap.add_argument('--reference',type=Path,help='Require full message equality with an earlier matched screen')
    ap.add_argument('--sampled-only',action='store_true')
    ap.add_argument('--behavior',action='store_true',help='Also check stops, strict tools and continuation, greedy and sampled')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    if args.block_verify and not args.kernels.startswith('mcblock,'):raise ValueError('block verifier requires mcblock hierarchy')
    report={'passed':False,'historical_baseline_only':True,'mc_override_loaded':args.kernels.startswith('mc'),
            'kernels':args.kernels,
            'block_verify':args.block_verify,
            'matched_reference':{'path':str(args.reference.resolve()),
                'receipt_sha256':sha256(args.reference/'receipt.json')} if args.reference else None,
            'cases':{},'profiles':{},'note':'Historical comparison, not an interleaved fresh production A/B.'}
    child=None
    cases=('thinking-sampled',) if args.sampled_only else CASES
    started=time.monotonic()
    with LOCK.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        service=subprocess.run(['systemctl','show','llama-swap.service','--property=ActiveState,MainPID','--no-pager'],
                               capture_output=True,text=True,check=True,timeout=15)
        write_json(args.out/'service-state.json',{'stdout':service.stdout})
        if 'MainPID=0' not in service.stdout:raise RuntimeError('llama-swap must already be stopped')
        try:
            out=args.out/'unprofiled';child,client=start(out,args.port,kernels=args.kernels,block_verify=args.block_verify)
            ready(client,child)
            warm={'model':'radiance-swift','messages':[{'role':'user','content':'Write a short Python loop.'}],
                  'temperature':0,'max_tokens':32,'reasoning_effort':'none','cache_prompt':False,'stream':False}
            client.get('/v1/chat/completions',warm);idle(client)
            for rep,order in enumerate((cases,tuple(reversed(cases)))):
                for name in order:
                    source=HISTORY/name
                    body=json.loads((source/'request.json').read_text())
                    result=measure(client,body,out/f'{name}-r{rep+1}')
                    old=json.loads((source/'result.json').read_text())
                    assert result['prompt_sha256']==old['prompt_sha256'],'request changed'
                    if name.endswith('greedy'):
                        previous=json.loads((source/'response.json').read_text())
                        current=json.loads((out/f'{name}-r{rep+1}'/'response.json').read_text())
                        assert current['choices'][0]['message']==previous['choices'][0]['message'],'greedy output changed'
                    if args.reference:
                        previous=json.loads((args.reference/'unprofiled'/f'{name}-r{rep+1}'/'response.json').read_text())
                        current=json.loads((out/f'{name}-r{rep+1}'/'response.json').read_text())
                        assert current['choices'][0]['message']==previous['choices'][0]['message'],'matched reference output changed'
                    report['cases'].setdefault(name,{'historical':old,'runs':[]})['runs'].append(result)
                    print(json.dumps({'phase':'unprofiled','case':name,'repeat':rep+1,
                        'generation_tps':result['generation_tps'],'total_ms':result['timings']['total_ms']}),flush=True)
            if args.behavior:
                report['behavior']={str(t):behavior_checks(client,out/f'behavior-t{t}',temperature=t) for t in (0,1)}
            audit=out/'audit';audit.mkdir();snapshot(client,audit)
            graph=json.loads((audit/'graph.json').read_text())
            projection=[o for o in graph['ops'] if o['op']=='gemm_nt_bf16_f32']
            selectors=[o for o in graph['ops'] if o['op']=='dflash_select_coupled']
            assert projection and selectors,'precision path not declared'
            assert all('hp_dtype=f32' in o['geometry'] for o in selectors),'selector feature dtype mismatch'
            if args.kernels.startswith('mc'):
                assert all(any((b.get('device') or {}).get('kernel')=='mc_reconstructed_dflash_select'
                               for b in o.get('bands',[])) for o in selectors),'reconstructed HIP selector not selected'
            else:
                assert not any('mc_reconstructed' in str(o.get('bands')) for o in graph['ops']),'MC override unexpectedly loaded'
            verifiers=[o for o in graph['ops'] if o['op']=='dflash_couple_verify']
            expected_verify='mcproto_dflash_verify_observed' if args.kernels.startswith(('mcproto','mcblock')) else 'spechub_dflash_couple_verify'
            assert verifiers and all(any((b.get('device') or {}).get('kernel')==expected_verify
                                        for b in o.get('bands',[])) for o in verifiers),'verifier route mismatch'
            if args.block_verify:
                blocks=[o for o in graph['ops'] if o['op']=='dflash_block_verify']
                assert blocks and all(any((b.get('device') or {}).get('kernel')=='mc_block_verify_observed'
                    for b in o.get('bands',[])) for o in blocks),'block route mismatch'
                assert 'kernel mc_block_verify_observed, domain device' in (out/'stderr.log').read_text(),\
                    'completed block verifier invocation evidence missing'
            report['precision_route_proved']=True
            stop_child(child);child=None
            for number,name in enumerate(cases):
                out=args.out/('profile-'+name);child,client=start(out,args.port+number+1,True,args.kernels,args.block_verify)
                ready(client,child)
                body=json.loads((HISTORY/name/'request.json').read_text());body['max_tokens']=128
                result=measure(client,body,out/'request')
                stop_child(child);child=None
                report['profiles'][name]=profile_rows(out/'stderr.log')
                print(json.dumps({'phase':'profile','case':name,**report['profiles'][name]}),flush=True)
            for data in report['cases'].values():
                data['median_generation_tps']=statistics.median(r['generation_tps'] for r in data['runs'])
                data['median_total_ms']=statistics.median(r['timings']['total_ms'] for r in data['runs'])
                data['generation_change_pct']=100*(data['median_generation_tps']/data['historical']['generation_tps']-1)
            report['passed']=True
        except BaseException as error:
            report['error']=repr(error)
            raise
        finally:
            stop_child(child)
            report['elapsed_s']=time.monotonic()-started
            write_json(args.out/'receipt.json',report)


if __name__=='__main__':main()
