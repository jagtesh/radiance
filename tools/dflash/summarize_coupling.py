#!/usr/bin/env python3
"""Compare measured DF16 coupling runs; require matching prompts and engine files."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    args = ap.parse_args()
    groups, paired, pins = defaultdict(list), defaultdict(dict), []
    for mode in ('off', 'on'):
        for context in (5000, 70000):
            directory = args.root/f'{mode}-{context}'
            launch = json.loads((directory/'launch.json').read_text())
            assert launch['passed'] and launch['child_returncode'] == 0, directory
            # The search-only harness fix changed the runner between baseline5K and later
            # runs. The inference engine/plugins/model must be identical across every run.
            pins.append({k:v for k,v in launch['sha256'].items() if
                '/radiance_home/' in k or k.endswith('/bin/radiance') or k.endswith('.rad')})
            for path in (directory/'measurements').glob('*.json'):
                j = json.loads(path.read_text())
                if 'ok' not in j:
                    continue
                assert j['ok']
                t = j['final']['timings']
                assert t['cache_n'] > 0 and t['predicted_n'] == 512
                m = {k.split('{')[0]: v for k,v in j['metrics_delta'].items()}
                row = dict(id=j['id'], mode=mode, context=context, task=j['id'].split('-'+j['sampling'])[0],
                    sampling=j['sampling'], repeat=j['repeat'], tps=j['generation_tps'],
                    acceptance=t['draft_n_accepted']/t['draft_n'],
                    cached=t['cache_n'], prompt=t['cache_n']+t['prompt_n'],
                    round_ms=1000*m['radiance:engine_step_seconds_decode_total']/m['radiance:engine_steps_decode_total'])
                key = (context, row['task'], row['sampling'])
                groups[(mode,)+key].append(row)
                paired[(context,j['id'])][mode] = j
    assert all(p == pins[0] for p in pins), 'Inference artifact mismatch'
    parity = []
    for key, pair in paired.items():
        a,b = pair['off'],pair['on']
        assert a['prompt_sha256'] == b['prompt_sha256'], key
        if a['sampling'] == 'greedy':
            parity.append({'context':key[0], 'id':key[1], 'same_tokens':a['tokens']==b['tokens']})
    table = []
    for context, task, sampling in sorted({key[1:] for key in groups}):
        row = dict(context=context,task=task,sampling=sampling)
        for mode in ('off','on'):
            values = groups[(mode,context,task,sampling)]
            row[mode] = {'repeats': len(values), **{field:statistics.median(v[field] for v in values)
                for field in ('tps','acceptance','round_ms')},
                'min_tps':min(v['tps'] for v in values), 'max_tps':max(v['tps'] for v in values),
                'cached_tokens':[v['cached'] for v in values]}
        row['change_percent'] = 100*(row['on']['tps']/row['off']['tps']-1)
        table.append(row)
    result = {'table':table,'greedy_parity':parity,'matched_inference_artifacts':True,
              'greedy_all_match':all(p['same_tokens'] for p in parity),
              'scope':'512-token cached screen; sampled fixed-seed text changes; not sustained or quality qualification'}
    (args.root/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print('| Context | Task | Sampling | Off tok/s | On tok/s | Change |')
    print('| ---: | --- | --- | ---: | ---: | ---: |')
    for r in table:
        print(f"| {r['context']} | {r['task']} | {r['sampling']} | {r['off']['tps']:.2f} | {r['on']['tps']:.2f} | {r['change_percent']:+.1f}% |")
    print('Greedy parity:', result['greedy_all_match'])


if __name__ == '__main__':
    main()
