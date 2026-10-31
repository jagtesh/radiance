#!/usr/bin/env python3
"""Summarize burst-aligned interval rates without treating short outputs as sustained."""
import argparse
import collections
import json
from pathlib import Path
import statistics


def summarize(directory):
    manifest=json.loads((directory/'manifest.json').read_text())
    buckets=collections.defaultdict(list)
    excluded=[]
    for prompt in manifest['prompts']:
        for mode in manifest['sampling']:
            for repeat in range(manifest['repeats']):
                name=f"{prompt['id']}-{mode['name']}-{repeat}"
                path=directory/(name+'.json')
                if not path.exists():excluded.append({'sample':name,'reason':'missing'});continue
                sample=json.loads(path.read_text())
                if not sample['ok'] or sample.get('early_stop',True):
                    excluded.append({'sample':name,'reason':'failed or early stop'});continue
                for index,interval in enumerate(sample['intervals']):
                    n=interval['to_token']-interval['from_token']
                    if interval.get('partial',False):
                        excluded.append({'sample':name,'interval':index,'reason':'partial tail','tokens':n});continue
                    buckets[prompt['category'],mode['name'],index].append(interval)
    rows=[]
    for (category,mode,index),intervals in sorted(buckets.items()):
        rates=[v['tps'] for v in intervals]
        rows.append({'category':category,'sampling':mode,'interval_index':index,
                     'includes_prefill':index==0,'samples':len(rates),
                     'from_token_min':min(v['from_token'] for v in intervals),
                     'to_token_max':max(v['to_token'] for v in intervals),
                     'token_span_min':min(v['to_token']-v['from_token'] for v in intervals),
                     'token_span_max':max(v['to_token']-v['from_token'] for v in intervals),
                     'median_tps':statistics.median(rates),'minimum_tps':min(rates),
                     'maximum_tps':max(rates)})
    return {'scope':'Client arrival rates at nominal 512-token boundaries. Burst alignment makes actual spans slightly shorter or longer; first interval includes prefill. Explicit partial tails and short outputs are excluded from this aggregation but retained in raw receipts.',
            'intervals':rows,'excluded':excluded,'acceptance':False}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('directory',type=Path)
    ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    result=summarize(args.directory);args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['intervals'],indent=2))
