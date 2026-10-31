#!/usr/bin/env python3
"""CPU-only exact accepted-token observer regression using a small mock inferior."""
from pathlib import Path
import argparse,subprocess,time,json,hashlib
from gdb_remote_exec import enqueue

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();out=a.out.resolve();out.mkdir(exist_ok=False,parents=True);binary=Path('/tmp/mc-unchanged-translators/token-observer-mock-v1');source=Path(__file__).with_name('gdb_token_observer.py').resolve();config={'output':str(out),'executable_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'replace_location':'&mock_route','handle_location':'*mock_handle','engine_fields':False};payload=out/'install.py';payload.write_text('namespace={}\nexec(compile('+repr(source.read_text())+', '+repr(str(source))+', "exec"), namespace)\nnamespace["install"]('+repr(config)+')\n');script=out/'mock.gdb';script.write_text('set pagination off\nset confirm off\nset debuginfod enabled off\nstart\nhbreak *mock_unused1\nhbreak *mock_unused2\nhbreak *mock_route\nhbreak *mock_progress\ncommands\nsilent\npython\nimport time\ntime.monotonic()\nend\ncontinue\nend\ncontinue\n')
 report={'passed':False,'scope':__doc__};p=None
 try:
  with (out/'stdout.log').open('wb') as stdout,(out/'stderr.log').open('wb') as stderr:
   p=subprocess.Popen(['gdb','-q','-batch','-x',str(script),'--args',str(binary),str(out/'go')],stdout=stdout,stderr=stderr);time.sleep(1);report['enqueue']=enqueue(p.pid,payload)
   deadline=time.monotonic()+8
   while not(out/'token-observer-install.json').exists() and time.monotonic()<deadline:time.sleep(.1)
   (out/'hello-request.json').write_text('{}\n');(out/'go').touch();p.wait(timeout=15)
  rows=[json.loads(l) for l in (out/'accepted-tokens.jsonl').read_text().splitlines()] if(out/'accepted-tokens.jsonl').exists() else[]
  report['passed']=(len(rows)==10 and [v['token_id'] for v in rows]==list(range(100,110)) and [v['native_generated_ordinal'] for v in rows]==list(range(1,11)) and [v['ordinal_in_phase'] for v in rows]==list(range(1,11)) and all(v['phase']=='hello' for v in rows) and not(out/'token-observer-error.json').exists());report['records']=len(rows)
 except Exception as e:report['error']=repr(e)
 finally:
  if p is not None and p.poll() is None:p.terminate();p.wait(timeout=5)
  report['returncode']=p.returncode if p else None;(out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report))
if __name__=='__main__':main()
