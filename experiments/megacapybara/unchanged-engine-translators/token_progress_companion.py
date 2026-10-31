#!/usr/bin/env python3
"""Bridge only newly observed accepted tokens into an existing progress log."""
import argparse,hashlib,json,time
from pathlib import Path

def latest(path):
 for line in reversed(path.read_text().splitlines()):
  try:return json.loads(line)
  except ValueError:continue
 return None

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seconds',type=int,default=2400);a=ap.parse_args();tokens=a.out/'accepted-tokens.jsonl';progress=a.out/'native-progress.jsonl';receipt=a.out/'token-progress-companion.json';assert not receipt.exists();initial=latest(tokens);previous=initial['sequence_index'] if initial else 0;started=time.monotonic();count=0
 report={'scope':'CPU record-only bridge of genuinely new accepted-token sequence observations; no synthetic heartbeat, native/GPU change or interpretation of merely captured graphs','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'initial_sequence_index':previous,'maximum_seconds':a.seconds,'started_monotonic':started};receipt.write_text(json.dumps(report,indent=2)+'\n')
 while time.monotonic()-started<a.seconds:
  native=json.loads((a.out/'receipt.json').read_text())
  if native.get('stop_reason'):report['stop_reason']='native run finalized';break
  row=latest(tokens)
  if row and row['sequence_index']>previous:
   assert row['monotonic']<=time.monotonic() and time.monotonic()-row['monotonic']<30,'Stale token cannot establish fresh progress'
   previous=row['sequence_index'];value={'kind':'accepted_token','monotonic':row['monotonic'],'sequence_index':previous,'phase':row['phase'],'native_generated_ordinal':row['native_generated_ordinal'],'record_only_companion':True}
   with progress.open('a') as target:target.write(json.dumps(value)+'\n')
   count+=1
  time.sleep(.25)
 else:report['stop_reason']='bounded companion deadline'
 report.update(appended_new_token_observations=count,final_sequence_index=previous,elapsed_seconds=time.monotonic()-started);receipt.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
