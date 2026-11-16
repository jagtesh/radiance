import re,subprocess,json,time,concurrent.futures
from pathlib import Path
root=Path('runtime/krea-dual-sampler');out=root/'halo-rows';out.mkdir(exist_ok=True)
rows=re.findall(r'\{ "(attn_[^"]+)"',Path('tests/halo_emu/paged_rows.inc').read_text())
assert rows and len(rows)==len(set(rows))
def run(name):
 start=time.monotonic();p=subprocess.run(['build/tests/halo_emu_paged',name],capture_output=True,timeout=100)
 (out/(name+'.log')).write_bytes(p.stdout+p.stderr)
 matches=re.findall(rb'paged attention: (\d+) case\(s\), (\d+) failure\(s\)',p.stdout)
 assert p.returncode==0 and matches and int(matches[-1][0])>0 and int(matches[-1][1])==0,(name,p.returncode)
 return dict(row=name,cases=int(matches[-1][0]),failures=0,seconds=time.monotonic()-start)
results=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 for result in pool.map(run,rows):
  results.append(result);(out/'results.json').write_text(json.dumps(results,indent=2)+'\n');print(result['row'],result['cases'],round(result['seconds'],2),flush=True)
assert len(results)==len(rows)
summary={'passed':True,'rows':len(rows),'cases':sum(x['cases'] for x in results),'method':'Same unmodified emulator binary; every declared row by exact name, max two concurrent processes. The aggregate CTest deadline was not changed.'}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)
