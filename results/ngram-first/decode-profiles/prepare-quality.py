"""Coordinator: create blinded pairs and record exact-text equivalences separately."""
import ast, hashlib, json, re, sys
from pathlib import Path
root=Path(__file__).resolve().parent
mode=sys.argv[1];first=int(sys.argv[2]);prefix={'df16':'','cascade-df16':'ngram16-df16-'}[mode]
map_path=root/'quality-mode-map.json';mapping=json.loads(map_path.read_text())
manifest=json.loads((root/'confirm-baseline/measurements/manifest.json').read_text())
for offset,task in enumerate(('code-cache','reason-schedule')):
 case=f'case{first+offset}'
 candidate=json.loads((root/f'confirm-{mode}/measurements/{prefix}{task}-greedy-0.json').read_text())
 baseline=json.loads((root/f'confirm-baseline/measurements/{task}-greedy-0.json').read_text())
 equivalent=[]
 for other,otherprefix in [('baseline',''),('ngram16','ngram16-')]:
  path=root/f'confirm-{other}/measurements/{otherprefix}{task}-greedy-0.json'
  if path.exists() and json.loads(path.read_text())['output_text']==candidate['output_text']:equivalent.append(other)
 mapping[case]={'task':task,'A':mode,'B':'baseline','candidate_exact_text_equivalent_to':equivalent}
 for label,sample in [('A',candidate),('B',baseline)]:
  (root/f'quality-input/{case}-{label}.txt').write_text(sample['output_text'])
 spec=next(p for p in manifest['prompts'] if p['id']==task)
 (root/f'quality-input/{case}-task.txt').write_text('\n\n'.join(spec[k] for k in ['task','context','instruction'])+'\n')
 print(case,task,'equivalent',equivalent,'stop',candidate['final']['stop_type'])
 if task=='code-cache':
  blocks=re.findall(r'```(?:python|py)?\n(.*?)```',candidate['output_text'],re.S)
  out=root/f'quality-execution/{mode}';out.mkdir(exist_ok=True)
  if len(blocks)==1:
   ast.parse(blocks[0]);(out/'test_generated_cache.py').write_text(blocks[0]);print('extracted executable block')
  else:
   (out/'blocks.json').write_text(json.dumps(blocks,indent=2)+'\n');print('multiple/no fenced blocks:',len(blocks))
map_path.write_text(json.dumps(mapping,indent=2)+'\n')
