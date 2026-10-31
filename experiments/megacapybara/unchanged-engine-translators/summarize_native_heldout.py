#!/usr/bin/env python3
"""Offline summary of the original context4096 diagnostic fixture replay."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
base=ROOT/'experiments/megacapybara/results/20261031-native-hip-heldout-v8'
report=dict(scope='Single fresh replay per original fixture; context4096, output cap64. Long outputs are reasoning prefixes, not completed tasks. Sampled draft trees remain disabled.',runs=[],comparisons=[])
for mode in ('target','forest'):
    path=base/mode;r=json.loads((path/'receipt.json').read_text());assert r['passed'] and r['pinned_artifacts_unchanged']
    rows=[]
    for x in r['requests']:
        name=x['name'];before=json.loads((path/(name+'-stats-before.json')).read_text());after=x['stats']
        before=before.get('response',before);after=after.get('response',after)
        delta=lambda key:after['occupancy'][key]-before['occupancy'][key]
        response=json.loads((path/(name+'-response.json')).read_text());msg=response['choices'][0]['message']
        rows.append(dict(name=name,http_seconds=x['seconds'],usage=x['usage'],prefill_seconds=delta('reading'),decode_seconds=delta('generating'),http_tokens_per_second=x['usage']['completion_tokens']/x['seconds'],message_sha256=hashlib.sha256(json.dumps(msg,sort_keys=True).encode()).hexdigest(),finish_reason=response['choices'][0]['finish_reason']))
    report['runs'].append(dict(mode=mode,receipt=str(path/'receipt.json'),requests=rows))
for phase in ('hello','json','code-greedy','thinking-sampled'):
    left=json.loads((base/'target'/(phase+'-response.json')).read_text());right=json.loads((base/'forest'/(phase+'-response.json')).read_text())
    report['comparisons'].append(dict(phase=phase,native_target_vs_forest_message=left['choices'][0]['message']==right['choices'][0]['message'],usage_equal=left['usage']==right['usage']))
old=ROOT/'experiments/megacapybara/results/20261031-unchanged-engine-target-greedy-v22/code-greedy/response.json'
left=json.loads(old.read_text());right=json.loads((base/'target/code-greedy-response.json').read_text())
report['old_target_vs_native_coding']=dict(message_equal=left['choices'][0]['message']==right['choices'][0]['message'],usage_equal=left['usage']==right['usage'],scope='HTTP text/usage, not a new internal accepted-ID capture')
assert all(c['native_target_vs_forest_message'] and c['usage_equal'] for c in report['comparisons'] if c['phase']!='thinking-sampled')
assert all(report['old_target_vs_native_coding'][k] for k in ('message_equal','usage_equal'))
(base/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
