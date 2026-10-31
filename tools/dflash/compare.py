#!/usr/bin/env python3
"""Compare pinned suites; token identity is a greedy gate only."""
import argparse
import json
from pathlib import Path
import statistics


def compare(reference, candidate):
    a=json.loads((reference/'prompts.json').read_text())
    b=json.loads((candidate/'prompts.json').read_text())
    hashes=lambda rows:{r['id']:r['prompt_sha256'] for r in rows}
    if hashes(a)!=hashes(b):
        raise ValueError('rendered prompt hashes differ; comparison refused')
    results=[]
    for row in a:
        for sampling in ('greedy','sampled'):
            pairs=[]
            for repeat in range(5):
                name=f"{row['id']}-{sampling}-{repeat}.json"
                if not (reference/name).exists() or not (candidate/name).exists():
                    pairs.append({'repeat':repeat,'status':'pending'});continue
                base=json.loads((reference/name).read_text());test=json.loads((candidate/name).read_text())
                if not base['ok'] or not test['ok']:
                    pairs.append({'repeat':repeat,'status':'failed'});continue
                if base['early_stop'] or test['early_stop']:
                    pairs.append({'repeat':repeat,'status':'early-stop'});continue
                result={'repeat':repeat,'status':'measured','reference_tps':base['generation_tps'],
                        'candidate_tps':test['generation_tps'],
                        'ratio':test['generation_tps']/base['generation_tps']}
                if sampling=='greedy':
                    x,y=base['tokens'],test['tokens']
                    result['tokens_identical']=x==y
                    if x!=y:
                        result['first_mismatch']=next((i for i,(u,v) in enumerate(zip(x,y)) if u!=v),min(len(x),len(y)))
                pairs.append(result)
            good=[p for p in pairs if p['status']=='measured']
            item={'prompt':row['id'],'category':row['category'],'sampling':sampling,'pairs':pairs,
                  'median_tps_ratio':statistics.median(p['ratio'] for p in good) if good else None,
                  'all_five_measured':len(good)==5}
            if sampling=='greedy':item['greedy_parity']=len(good)==5 and all(p['tokens_identical'] for p in good)
            results.append(item)
    return {'prompts_identical':True,'comparisons':results,
            'sampled_correctness_note':'Fixed-seed token identity is not required across speculative algorithms. Distribution checks are separate.',
            'promotion':False,'promotion_note':'Ratios alone do not establish an improvement beyond measurement noise or satisfy full acceptance gates.'}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('reference',type=Path);ap.add_argument('candidate',type=Path);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();report=compare(args.reference,args.candidate)
    args.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps([{k:v for k,v in item.items() if k!='pairs'} for item in report['comparisons']],indent=2))
