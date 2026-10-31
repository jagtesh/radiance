#!/usr/bin/env python3
"""Summarize native receipts without promoting short outputs or missing gates."""
import argparse
import json
from pathlib import Path
import statistics


def summarize(directory):
    job = json.loads((directory/'manifest.json').read_text())
    contract = (job.get('repeats') == 5 and job.get('output_tokens') == 4096
                and job.get('prompt_tokens') == 2048 and len(job['prompts']) == 6
                and len({p['id'] for p in job['prompts']}) == 6
                and all(sum(p['category'] == c for p in job['prompts']) == 3
                        for c in ('coding', 'reasoning'))
                and job['sampling'] == [
                    {'name': 'greedy', 'temperature': 0, 'top_k': 20, 'top_p': .95},
                    {'name': 'sampled', 'temperature': 1, 'top_k': 20, 'top_p': .95}])
    rows = []
    for prompt in job['prompts']:
        for mode in job['sampling']:
            for repeat in range(job['repeats']):
                path = directory/f"{prompt['id']}-{mode['name']}-{repeat}.json"
                if not path.exists():
                    rows.append({'id': path.stem, 'category': prompt['category'],
                                 'sampling': mode['name'], 'status': 'pending'})
                    continue
                sample = json.loads(path.read_text())
                timing = sample.get('final', {}).get('timings', {})
                n = timing.get('predicted_n', 0)
                row = {'id': path.stem, 'category': prompt['category'], 'sampling': mode['name'],
                       'tokens': n, 'generation_tps': sample.get('generation_tps'),
                       'status': ('failed' if not sample['ok'] else
                                  'early-stop' if n < job['output_tokens'] else
                                  'short-cap' if n < 4096 else 'sustained'),
                       'ttft_ms': timing.get('ttft_ms'), 'prefill_ms': timing.get('prompt_ms'),
                       'total_ms': sample.get('client_total_ms')}
                delta = sample.get('metrics_delta', {})
                def counter(name):
                    return sum(v for k, v in delta.items() if k.split('{')[0] == 'radiance:'+name)
                rounds = counter('engine_steps_decode_total')
                seconds = counter('engine_step_seconds_decode_total')
                if rounds > 0 and seconds > 0:
                    # Whole-request deltas, including tail effects. These are charged
                    # scheduler proxies, not isolated device stage timings.
                    row.update(charged_round_ms=1000*seconds/rounds,
                               committed_tokens_per_charged_round=n/rounds,
                               committed_tokens_per_round_needed_for_150=150*seconds/rounds)
                drafts = timing.get('draft_n', 0)
                row['acceptance'] = timing.get('draft_n_accepted', 0)/drafts if drafts else None
                readings = [sample[k] for k in ('memory_before', 'memory_after') if k in sample]
                row['minimum_observed_free_bytes'] = min(
                    (r['mem_info_vram_total']-r['mem_info_vram_used'] for r in readings), default=None)
                row['intervals'] = sample.get('intervals', [])
                rows.append(row)
    groups = []
    for category in ('coding', 'reasoning'):
        for mode in ('greedy', 'sampled'):
            selected = [r for r in rows if r['category']==category and r['sampling']==mode]
            eligible = [r for r in selected if r['status']=='sustained']
            median = statistics.median(r['generation_tps'] for r in eligible) if eligible else None
            groups.append({'category': category, 'sampling': mode, 'sustained_samples': len(eligible),
                           'early_stops': sum(r['status']=='early-stop' for r in selected),
                           'short_caps': sum(r['status']=='short-cap' for r in selected),
                           'pending': sum(r['status']=='pending' for r in selected),
                           'failures': sum(r['status']=='failed' for r in selected),
                           'median_generation_tps': median,
                           'throughput_gate_passed': contract and len(eligible)==15 and median>=150})
    return {'groups': groups, 'samples': rows, 'accepted': False, 'suite_contract_valid': contract,
            'remaining_acceptance_gates': ['ten-minute sequential soak', 'completed-answer checks',
                                           '8K-prompt regression', 'continuous 6 GiB headroom verification'],
            'round_metrics_scope': 'Whole-request scheduler deltas; prefill/tail effects may be charged.',
            'memory_scope': 'Before/after snapshots only; no claim about peak VRAM.'}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory', type=Path)
    args = ap.parse_args()
    report = summarize(args.directory)
    (args.directory/'analysis.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report['groups'], indent=2))
