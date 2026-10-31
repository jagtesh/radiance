#!/usr/bin/env python3
"""Study measured high-throughput runs without conflating them with qualification."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def study(directory):
    manifest=json.loads((directory/'manifest.json').read_text())
    groups=[];pins={}
    for prompt in manifest['prompts']:
        for mode in manifest['sampling']:
            rows=[]
            for repeat in range(manifest['repeats']):
                path=directory/f"{prompt['id']}-{mode['name']}-{repeat}.json"
                x=json.loads(path.read_text());pins[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
                def counter(name):
                    return sum(v for k,v in x['metrics_delta'].items()
                               if k.split('{')[0]=='radiance:'+name)
                rounds=counter('engine_steps_decode_total');seconds=counter('engine_step_seconds_decode_total')
                timing=x['final']['timings'];tokens=timing['predicted_n']
                eligible=x['ok'] and tokens>=4096 and not x['early_stop']
                rows.append({'repeat':repeat,'eligible_long_output':eligible,'tokens':tokens,
                    'generation_tps':x['generation_tps'],'charged_round_ms':1000*seconds/rounds,
                    'committed_per_round':tokens/rounds,'yield_needed_at_current_round_ms':150*seconds/rounds,
                    'round_ms_needed_at_current_yield':1000*tokens/rounds/150,
                    'acceptance':timing['draft_n_accepted']/timing['draft_n'],
                    'intervals':x['intervals']})
            good=[r for r in rows if r['eligible_long_output']]
            group={'prompt':prompt['id'],'category':prompt['category'],'sampling':mode['name'],
                   'samples':rows,'long_samples':len(good),'at_least_150':sum(r['generation_tps']>=150 for r in good)}
            for field in ('generation_tps','charged_round_ms','committed_per_round','acceptance',
                          'yield_needed_at_current_round_ms','round_ms_needed_at_current_yield'):
                group['median_'+field]=statistics.median(r[field] for r in good) if good else None
            groups.append(group)
    return {'source':str(directory),'scope':'Measured whole-request decode counters. Interval rates are client arrivals and first interval includes prefill. Separate medians are not ratio estimators.',
            'qualified_150_tps':False,'groups':groups,'sha256':pins}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('directories',type=Path,nargs='+')
    ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    result={'studies':[study(p) for p in args.directories],
            'interpretation':'Compare yield and round time before proposing changes; no speedups inferred from components.'}
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    for study_result in result['studies']:
        for g in study_result['groups']:
            print(study_result['source'],g['prompt'],g['sampling'],g['median_generation_tps'],g['at_least_150'])
if __name__=='__main__':main()
