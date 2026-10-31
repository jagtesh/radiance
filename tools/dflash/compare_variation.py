#!/usr/bin/env python3
"""Fixed-suite bootstrap intervals; never equate them with promotion or generalization."""
import argparse
import json
from pathlib import Path
import random
import statistics
from compare import compare


def percentile(values,q):
    ordered=sorted(values);at=q*(len(ordered)-1);i=int(at)
    return ordered[i]+(ordered[min(i+1,len(ordered)-1)]-ordered[i])*(at-i)


def analyze(reference,candidate,trials=10000):
    matched=compare(reference,candidate)
    result=[];rng=random.Random(150)
    for category in ('coding','reasoning'):
        for sampling in ('greedy','sampled'):
            groups=[r for r in matched['comparisons'] if r['category']==category and r['sampling']==sampling]
            item={'category':category,'sampling':sampling,'complete':len(groups)==3 and all(r['all_five_measured'] for r in groups)}
            if not item['complete']:result.append(item);continue
            baselines=[[p['reference_tps'] for p in r['pairs']] for r in groups]
            candidates=[[p['candidate_tps'] for p in r['pairs']] for r in groups]
            a=statistics.median(x for row in baselines for x in row)
            b=statistics.median(x for row in candidates for x in row)
            ratios=[]
            # Resample repeats within each fixed prompt, independently between
            # bundles. Sampled algorithms need not emit identical seeded text.
            for _ in range(trials):
                aa=[rng.choice(row) for row in baselines for _ in range(5)]
                bb=[rng.choice(row) for row in candidates for _ in range(5)]
                ratios.append(statistics.median(bb)/statistics.median(aa))
            low,high=percentile(ratios,.00625),percentile(ratios,.99375)
            item.update(reference_median_tps=a,candidate_median_tps=b,ratio=b/a,
                        ratio_interval_98_75_percent=[low,high],
                        improvement_beyond_within_run_variation=low>1)
            if sampling=='greedy':item['all_tokens_identical']=all(r['greedy_parity'] for r in groups)
            result.append(item)
    return {'groups':result,'bootstrap_trials':trials,'seed':150,'promotion':False,
            'scope':'Independent repeat resampling within each of three fixed prompts. Nominal 98.75% percentile intervals use Bonferroni-adjusted tails for four comparisons; five repeats cannot guarantee coverage. This describes variation in these runs; it cannot rule out thermal drift, order effects, or workload bias. No performance gains are added across components.'}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('reference',type=Path);ap.add_argument('candidate',type=Path)
    ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    result=analyze(args.reference,args.candidate);args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['groups'],indent=2))
