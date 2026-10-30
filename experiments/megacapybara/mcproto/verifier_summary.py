#!/usr/bin/env python3
"""Compare saved, same-sampler serving evidence; never launches a GPU workload."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',type=Path,default=Path('experiments/megacapybara/results/20261030-mcproto'))
    ap.add_argument('--candidate',default='reconstructed-verifier-serving',help='Completed candidate run directory under --results')
    args=ap.parse_args();base=args.results
    old_dir=base/'reconstructed-full-support-serving';new_dir=base/args.candidate
    load=lambda p:json.loads(p.read_text())
    old=load(old_dir/'receipt.json');new=load(new_dir/'receipt.json')
    assert old['passed'] and new['passed'] and new['precision_route_proved']
    case='thinking-sampled';before=old['cases'][case];after=new['cases'][case]
    equal=[]
    for repeat in (1,2):
        name=f'{case}-r{repeat}'
        previous=load(old_dir/'unprofiled'/name/'response.json')
        current=load(new_dir/'unprofiled'/name/'response.json')
        equal.append(previous['choices'][0]['message']==current['choices'][0]['message'])
    def cost(receipt):
        return {op:next(r['us_per_call'] for r in receipt['profiles'][case]['rows'] if r['op']==op)
                for op in ('dflash_select_coupled','dflash_couple_verify','sample_topk')}
    old_cost=cost(old);new_cost=cost(new)
    result={'passed':True,'scope':'Two-repeat saved workload; serial historical comparisons, not interleaved A/B',
            'draft_top_p':1,'target_top_p':.95,'sampled_messages_identical_to_old_verifier':equal,
            'generation_tps':{'old_verifier':before['median_generation_tps'],
                              'new_verifier':after['median_generation_tps'],
                              'historical_production':after['historical']['generation_tps']},
            'total_ms':{'old_verifier':before['median_total_ms'],'new_verifier':after['median_total_ms'],
                        'historical_production':after['historical']['timings']['total_ms']},
            'new_vs_old_verifier_generation_pct':100*(after['median_generation_tps']/before['median_generation_tps']-1),
            'profile_us_per_call':{'old_verifier':old_cost,'new_verifier':new_cost},
            'profile_verifier_speedup':old_cost['dflash_couple_verify']/new_cost['dflash_couple_verify'],
            'receipts_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (old_dir/'receipt.json',new_dir/'receipt.json')},
            'note':'Profile launches synchronize. Do not use profiled TPS as normal serving performance; seed-stream/RRS parity remains incomplete.'}
    assert all(equal),'sampled full messages changed versus the same sampler with old verifier'
    (new_dir/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
