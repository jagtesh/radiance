#!/usr/bin/env python3
"""Attribute reached first rejections to sequential C++ runner requests."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from first_rejection_report import report


def summarize(folder):
    job=json.loads((folder/'measurements/manifest.json').read_text())
    names=[f"{p['id']}-{m['name']}-{r}" for r in range(job['repeats'])
           for p in job['prompts'] for m in job['sampling']]
    completed=[];active=None;lines=[]
    for line in (folder/'server.log').read_text().splitlines():
        start=re.search(r'\breq (\S+) completion stream ',line)
        if start:
            if active is not None:raise ValueError('overlapping requests')
            active=start[1];lines=[]
        if active is not None:
            lines.append(line)
            if f'req {active} done ' in line:
                completed.append((active,report(lines),lines));active=None
    if active is not None or len(completed)!=len(names):raise ValueError('incomplete request log')
    results=[]
    for name,(request,attribution,request_lines) in zip(names,completed):
        sample=json.loads((folder/'measurements'/f'{name}.json').read_text())
        if not sample['ok'] or not attribution['valid']:raise ValueError('invalid sample or attribution')
        ranks=[];seen=set();records={(r['step'],r['seq']):r for r in attribution['records'] if r['matched']}
        for line in request_lines:
            if not line.startswith('dflash_rejection_rank '):continue
            fields=dict(item.split('=') for item in line.split()[1:])
            rank={k:int(v) for k,v in fields.items()}
            key=(rank['step'],rank['seq']);record=records.get(key)
            if key in seen or record is None or rank['offset']!=record['offset']:
                raise ValueError('rank record has no unique matched rejection')
            seen.add(key)
            cr,rr,sr=(rank[k] for k in ('target_coarse_rank','target_retained_rank','selected_retained_rank'))
            if not (-1<=cr<32 and -1<=rr<16 and 0<=sr<16) or (cr>=0)!=bool(record['coarse']) or (rr>=0)!=bool(record['retained']):
                raise ValueError('rank disagrees with membership or bounds')
            ranks.append(rank)
        if ranks and len(ranks)!=len(records):raise ValueError('partial rank coverage')
        results.append({'sample':name,'request_id':request,'prompt_sha256':sample['prompt_sha256'],
                        'tokens':len(sample['tokens']),'attribution':attribution,'rejection_ranks':ranks})
    return {'scope':'Separate diagnostic with readback and issue-ahead disabled. Reached first-rejection membership only, not throughput or a counterfactual acceptance gain.',
            'rank_order':'Coarse head and retained head-rerank order before conditional edge scoring; not conditional proposal rank. Accepted rounds are not ranked here.',
            'requests':results,'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [folder/'server.log',folder/'launch.json',folder/'measurements/manifest.json']}}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('folder',type=Path)
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    result=summarize(a.folder);a.out.write_text(json.dumps(result,indent=2)+'\n')
    for r in result['requests']:
        print(r['sample'],r['attribution']['capture_coverage'],r['attribution']['categories'])
