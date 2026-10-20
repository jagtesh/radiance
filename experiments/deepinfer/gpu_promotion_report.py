#!/usr/bin/env python3
"""Offline validation of the default GPU snapshot implementation."""
import json
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'experiments/deepinfer/results/gpu-promotion'

def load(name):
    p = OUT / name
    return [json.loads(line) for line in (p / 'requests.jsonl').read_text().splitlines()], json.loads((p / 'summary.json').read_text())

def paired(a, b):
    return {'requests': len(a), 'all_successful': all(r['ok'] for r in a+b),
            'prompt_hashes_equal': len(a)==len(b) and all(x['prompt_sha256']==y['prompt_sha256'] for x,y in zip(a,b)),
            'token_arrays_equal': len(a)==len(b) and all(x['tokens']==y['tokens'] for x,y in zip(a,b))}

def warm(rows):
    rows = [r for r in rows if r.get('ok') and r['timings'].get('cache_n', 0)>0]
    return {'requests':len(rows), 'ttft_median_ms':statistics.median(r['ttft_ms'] for r in rows),
            'generation_ms_median':statistics.median(r['timings']['predicted_ms'] for r in rows)}

original, orig_summary = load('original-prefix')
gpu, gpu_summary = load('gpu-prefix')
switched, switch_summary = load('gpu-two-conversations')
moving, moving_summary = load('gpu-moving-checkpoint')
prior = ROOT / 'experiments/deepinfer/results/followup-moving/moving-checkpoint-baseline/requests.jsonl'
prior_rows = [json.loads(line) for line in prior.read_text().splitlines()]
proof={}
for name in ['gpu-prefix','gpu-two-conversations','gpu-moving-checkpoint']:
    text=(OUT/name/'server.log').read_text()
    proof[name]={'restores':[dict(position=int(p),blocks=int(b),slot=int(s)) for p,b,s in re.findall(r'draft snapshot: restored position=(\d+) blocks=(\d+) slot=(\d+)',text)],
                 'captured_bytes':sorted(set(map(int,re.findall(r'draft snapshot: captured position=\d+ bytes=(\d+)',text)))),
                 'budget_lines':[line for line in text.splitlines() if any(term in line for term in ['draft snapshots','unclaimed','114656 tokens'])]}
result={'scope':'C1/TP1, context114656, reserve11264MiB, old production plugins, no experiment enablement flags; one run per case, exploratory timings',
        'prefix_parity':paired(original,gpu), 'baseline_warm':warm(original),'gpu_warm':warm(gpu),
        'baseline_total_tps':orig_summary['aggregate_output_tps'],'gpu_total_tps':gpu_summary['aggregate_output_tps'],
        'switching':{'summary':switch_summary,'all_same_kind_tokens_equal':all(r['tokens']==switched[r['index']%2]['tokens'] for r in switched)},
        'moving_parity':paired(prior_rows,moving),'moving_summary':moving_summary,'execution_proof':proof}
(OUT/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
a,b=result['baseline_warm'],result['gpu_warm']
(OUT/'README.md').write_text(f'''# Default GPU snapshot promotion validation

C1/TP1, full configured context 114656 and 11264 MiB reserve. Existing production architecture/kernel plugins. Snapshot caching requires no environment flags. One serving run per case; timings are exploratory.

- Prefix requests: {result['prefix_parity']}.
- Warm first-token latency: {a['ttft_median_ms']:.2f} → {b['ttft_median_ms']:.2f} ms.
- Warm generation time: {a['generation_ms_median']:.2f} → {b['generation_ms_median']:.2f} ms.
- Total throughput including cold request: {result['baseline_total_tps']:.2f} → {result['gpu_total_tps']:.2f} tok/s.
- Alternating conversations preserve per-kind output tokens: {result['switching']['all_same_kind_tokens_equal']}.
- Moving checkpoint output parity against the prior matched baseline: {result['moving_parity']}.

`validation.json` saves real restore positions/slots, snapshot bytes and memory-budget lines. Raw requests, binary hashes, invocation flags, logs and host state remain beside this report. Regression logs and deployment health are in `validation/`.
''')
print(json.dumps({k:result[k] for k in ['prefix_parity','baseline_warm','gpu_warm','moving_parity']}))
