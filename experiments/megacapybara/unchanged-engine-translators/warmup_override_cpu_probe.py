#!/usr/bin/env python3
"""CPU register override and four-slot token-observer handoff regression."""
import argparse,hashlib,json,subprocess
from pathlib import Path
BASE=Path(__file__).resolve().parent
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False);out=a.out.resolve();binary=out/'mock';subprocess.run(['cc','-O0','-g','-fno-pie','-no-pie',str(BASE/'warmup_override_mock.c'),'-o',str(binary)],check=True)
 saved=out/'observer.py';saved.write_text((BASE/'gdb_token_observer.py').read_text());configuration={'output':str(out),'executable_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'replace_location':'(unsigned long)&warmup_override_site','handle_location':'*handle','engine_fields':False}
 script=out/'test.gdb';script.write_text('set pagination off\nset confirm off\nstart\nhbreak placeholder1\nhbreak placeholder2\nhbreak placeholder3\nhbreak *warmup_override_site\ncommands\nsilent\npython\nimport gdb,json\nfrom pathlib import Path\nbefore=int(gdb.parse_and_eval("$eax"));assert before==4096\ngdb.execute("set $eax = 1024")\nnamespace={}\nexec(compile('+repr(saved.read_text())+','+repr(str(saved))+',"exec"),namespace)\nnamespace["install"]('+repr(configuration)+')\nPath('+repr(str(out/'override.json'))+').write_text(json.dumps({"before":before,"after":int(gdb.parse_and_eval("$eax")),"enabled_hardware_slots":sum(b.enabled and b.type==gdb.BP_HARDWARE_BREAKPOINT for b in gdb.breakpoints())}))\nend\ncontinue\nend\ncontinue\n')
 result=subprocess.run(['gdb','-q','-batch','-x',str(script),'--args',str(binary)],capture_output=True,text=True,timeout=30);(out/'stdout.log').write_text(result.stdout);(out/'stderr.log').write_text(result.stderr);assert result.returncode==0,result.stderr
 values=[json.loads(line) for line in result.stdout.splitlines() if line.startswith('{"settings_context"')];assert values==[{'settings_context':4096,'engine_context':4096,'lengths':[624,824]}],values
 override=json.loads((out/'override.json').read_text());assert override=={'before':4096,'after':1024,'enabled_hardware_slots':4}
 tokens=[json.loads(line) for line in(out/'accepted-tokens.jsonl').read_text().splitlines()];assert [row['token_id'] for row in tokens]==[100,101,102];assert [row['native_generated_ordinal'] for row in tokens]==[1,2,3];assert not(out/'token-observer-error.json').exists()
 receipt={'passed':True,'gpu_used':False,'scope':'CPU mock of audited native local warmup-length instruction sequence, real GDB one-time register override and hardware-slot handoff; not original-engine execution','override':override,'unchanged_context_and_lengths':values[0],'accepted_tokens':[r['token_id'] for r in tokens]};(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
if __name__=='__main__':main()
