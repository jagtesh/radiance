#!/usr/bin/env python3
"""Summarize the short forest routing controls without promoting their TPS."""
import argparse,hashlib,json
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--results',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    names=['20261031-forest-linear-control-v2','20261031-linear-noahead-control-v1',
           '20261031-native-serial-control-v1','20261031-native-forest-smoke-v2',
           '20261031-forest-chain-control-v1','20261031-chain-linear-gdn-control-v1',
           '20261031-chain-linear-forward-control-v1','20261031-native-forest-smoke-v3']
    samples={};pins={};memory={}
    for name in names:
        folder=a.results/name;p=folder/'measurements/code-cache-greedy-0.json'
        x=json.loads(p.read_text());assert x['ok'] and len(x['tokens'])==128
        samples[name]=x;pins[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        telemetry=[json.loads(s) for s in (folder/'vram.jsonl').read_text().splitlines()]
        free=[(x['total_bytes']-x['used_bytes'])/2**30 for x in telemetry if 'total_bytes' in x]
        memory[name]={'minimum_free_gib':min(free) if free else None}
    comparisons=[]
    for control in names[:3]:
        for name in names[3:]:
            x,y=samples[control],samples[name];assert x['prompt_sha256']==y['prompt_sha256']
            first=next((i for i,(u,v) in enumerate(zip(x['tokens'],y['tokens'])) if u!=v),None)
            comparisons.append({'control':control,'candidate':name,'tokens':128,'exact':first is None,
                                'first_difference_zero_based':first})
    report={'scope':'Short diagnostic controls only; no sustained throughput or completed-answer qualification',
            'qualified_150_tps':False,'comparisons':comparisons,'memory':memory,
            'routing':{n:{k:v for k,v in x['metrics_delta'].items() if 'forest_' in k} for n,x in samples.items()},
            'sha256':pins}
    (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'controls':len(names),'comparisons':len(comparisons),'qualified_150_tps':False}))
if __name__=='__main__':main()
