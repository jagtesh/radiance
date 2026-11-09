"""Check literal reference copying; distinguish correct prefixes from completed tasks."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent
rows=[]
for name in ('baseline','ngram16','df16','cascade-df16'):
 directory=root/f'confirm-{name}'/'measurements'
 if not (directory/'manifest.json').exists():continue
 job=json.loads((directory/'manifest.json').read_text())
 prompts={p['id']:p['prompt'] for p in json.loads((directory/'prompts.json').read_text())}
 for spec in job['prompts']:
  if spec['category']!='copying':continue
  prompt=prompts[spec['id']]
  reference=prompt.split('\n\nReference material:\n',1)[1].rsplit('\n'+spec['instruction'],1)[0]
  expected=reference*2
  for path in directory.glob('*-greedy-*.json'):
   s=json.loads(path.read_text())
   if spec['id']+'-greedy-' not in s['id']:continue
   actual=s['output_text'];n=min(len(actual),len(expected))
   diff=next((i for i,(a,b) in enumerate(zip(actual,expected)) if a!=b),None)
   exact=actual.rstrip('\n')==expected.rstrip('\n')
   rows.append({'mode':name,'task':spec['id'],'tokens':len(s['tokens']),
                'stop':s['final']['stop_type'],'expected_chars':len(expected),
                'actual_chars':len(actual),'first_difference_in_shared_prefix':diff,
                'excess_chars':max(0,len(actual)-len(expected)),
                'matches_expected_shared_prefix':diff is None,'exact_two_copies':exact})
(root/'quality-copy-check.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
