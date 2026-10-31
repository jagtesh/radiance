#!/usr/bin/env python3
"""CPU preparation only; generated jobs run with native_timing, without Python.

Reuse the pinned checkpoint/runtime preparation, keep the original payloads and
compatibility features, and explicitly record compiled candidate hashes.
"""
import argparse,hashlib,json,os
from pathlib import Path
import run_native as old

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--library',required=True,type=Path)
    ap.add_argument('--audit',required=True,type=Path)
    ap.add_argument('--context',type=int,default=1024)
    ap.add_argument('--fp8-matrix',action='store_true')
    ap.add_argument('--dot4-small',action='store_true')
    a=ap.parse_args();a.out.mkdir(exist_ok=False,parents=True)
    config=json.loads(Path(__file__).with_name('native-forest-config.json').read_text())
    config.update(context=a.context,observer_enabled=False,trace_enabled=False)
    prepared=old.prepare(config,False)
    fixtures=[]
    for name in ('hello','json'):
        body=json.loads((old.ROOT/'experiments/megacapybara/results/20261031-unchanged-engine-branch-tree-v21'/f'{name}-request.json').read_text())
        fixtures.append(dict(name=name,body=body,finish_reason='stop'))
    body=dict(model='qwen3.8-27b',messages=[dict(role='user',content='Write integers from 1 to 200, one per line, without explanation.')],max_tokens=64,temperature=0,seed=42,stream=False,reasoning_effort='none',chat_template_kwargs=dict(enable_thinking=False))
    fixtures.extend(dict(name=f'count-{i}',body=body,finish_reason='length') for i in range(3))
    build=a.library.resolve().parent
    pinned=[a.library,a.audit]+[build/n for n in ('native_gemv.hip','native_gemv_adapter.h','native_timing.cpp','native-timing') if (build/n).exists()]
    hashes={str(p.resolve()):old.sha(p) for p in pinned}
    for mode in ('target','linear','forest'):
        for native in (False,True):
            name=f'{mode}-'+('hip' if native else 'translated')
            out=(a.out/name).resolve();cfg=dict(config)
            cfg.update(draft_tree=15 if mode=='forest' else 0,draft_len=0 if mode=='forest' else 1)
            cmd=old.build_command(cfg,prepared,prepared['engine'])
            if mode=='target':
                for flag in ('--drafter','--speculator'):
                    ix=cmd.index(flag);del cmd[ix:ix+2]
                cmd+=['--no-speculation']
            env=old.build_environment(cfg,prepared,out)
            # Only explicit non-secret launch overrides belong in the receipt.
            selected={k:v for k,v in env.items() if k.startswith(('MC_','MEGACAPYBARA_','LD_','ZLUDA_','XDG_'))}
            selected['LD_AUDIT']=str(a.audit.resolve())
            unset=['LD_PRELOAD','MC_NATIVE_GEMV_LIBRARY','MEGACAPYBARA_DN_VERIFY_SEQ','MC_NATIVE_GEMV_POLICY']
            if native:
                selected['LD_PRELOAD']=str(a.library.resolve());selected['MC_NATIVE_GEMV_LIBRARY']=str(a.library.resolve())
                unset=unset[2:]
                if a.fp8_matrix or a.dot4_small:
                    selected['MC_NATIVE_GEMV_POLICY']='fp8-dot4' if a.dot4_small else 'fp8';unset.remove('MC_NATIVE_GEMV_POLICY')
            job=dict(out=str(out),engine=prepared['engine'],settings=prepared['settings'],port=cfg['port'],command=cmd,environment=selected,unset_environment=unset,fixtures=fixtures,startup_timeout=1800,prepared=prepared,source_hashes=hashes,context=a.context,mode=mode,native_gemv=native,diagnostics=False)
            (a.out/(name+'.json')).write_text(json.dumps(job,indent=2)+'\n')
    print(a.out)
if __name__=='__main__':main()
