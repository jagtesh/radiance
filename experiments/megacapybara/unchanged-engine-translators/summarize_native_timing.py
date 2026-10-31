#!/usr/bin/env python3
"""Offline summary of native C++ timing receipts; never executes inference."""
import argparse,hashlib,json,re,statistics
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('runs',nargs='+',type=Path);ap.add_argument('--out',required=True,type=Path)
    a=ap.parse_args();report=dict(scope='Bounded same-Tiny greedy inference timing; one R9700, context1024, concurrency1, FP8 activations, BF16 KV. Three repeated 30-input/64-output counting requests. No completed-long-task, sampled-law or concurrency claim.',runs=[],comparisons=[])
    for p in a.runs:
        r=json.loads((p/'receipt.json').read_text());assert r['passed'],p
        mode=r['manifest']['mode'];requests=[]
        for row in r['requests']:
            name=row['name'];before=json.loads((p/(name+'-stats-before.json')).read_text());after=row['stats']
            before=before.get('response',before);after=after.get('response',after)
            occupancy=lambda s,k:s.get('occupancy',{}).get(k,0.)
            prefill=occupancy(after,'reading')-occupancy(before,'reading')
            generating=occupancy(after,'generating')-occupancy(before,'generating')
            response=json.loads((p/(name+'-response.json')).read_text());choice=response['choices'][0]
            content=choice['message'].get('content','') or '';reasoning=choice['message'].get('reasoning_content','') or ''
            requests.append(dict(name=name,http_seconds=row['seconds'],prefill_occupancy_seconds=prefill,decode_occupancy_seconds=generating,usage=row['usage'],useful_http_tokens_per_second=row['usage']['completion_tokens']/row['seconds'],decode_occupancy_tokens_per_second=row['usage']['completion_tokens']/generating if generating else None,finish_reason=choice['finish_reason'],content_sha256=hashlib.sha256(content.encode()).hexdigest(),reasoning_sha256=hashlib.sha256(reasoning.encode()).hexdigest()))
        count=[x for x in requests if x['name'].startswith('count-')]
        log=(p/'stdout.log').read_text(errors='replace');warmups=[]
        for line in log.splitlines():
            if 'warm-up:' not in line:continue
            m=re.search(r'(prefill )?(\d+) tokens in ([\d.]+) s',line)
            if m:warmups.append(dict(phase='prefill' if m[1] else 'decode',tokens=int(m[2]),seconds=float(m[3])))
        report['runs'].append(dict(path=str(p),mode=mode,native=r['manifest']['native_gemv'],policy=r['manifest']['environment'].get('MC_NATIVE_GEMV_POLICY','fp16') if r['manifest']['native_gemv'] else 'translated',startup_seconds=r['startup_seconds'],warmups=warmups,requests=requests,count_median_http_seconds=statistics.median(x['http_seconds'] for x in count),count_median_http_tokens_per_second=statistics.median(x['useful_http_tokens_per_second'] for x in count),count_median_prefill_seconds=statistics.median(x['prefill_occupancy_seconds'] for x in count),count_median_decode_seconds=statistics.median(x['decode_occupancy_seconds'] for x in count),receipt_sha256=hashlib.sha256((p/'receipt.json').read_bytes()).hexdigest()))
    baselines=[r for r in report['runs'] if r['mode']=='target' and not r['native']]
    if baselines:
        b=baselines[0]
        for r in report['runs']:
            if not r['native']:continue
            comparisons=[]
            for x,y in zip(b['requests'],r['requests']):
                assert x['name']==y['name']
                comparisons.append(dict(name=x['name'],exact_http_content=x['content_sha256']==y['content_sha256'],exact_reasoning_content=x['reasoning_sha256']==y['reasoning_sha256'],usage_equal=x['usage']==y['usage'],finish_equal=x['finish_reason']==y['finish_reason']))
            report['comparisons'].append(dict(baseline=b['path'],candidate=r['path'],http_text_and_usage_comparison=comparisons,count_speedup=b['count_median_http_seconds']/r['count_median_http_seconds']))
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    for r in report['runs']:print(r['mode'],r['policy'],round(r['count_median_http_seconds'],3),round(r['count_median_http_tokens_per_second'],3))
if __name__=='__main__':main()
