#!/usr/bin/env python3
"""CPU complete override→normal forget return→record-only token observer gate."""
import argparse,hashlib,json,struct,subprocess
from pathlib import Path
BASE=Path(__file__).resolve().parent
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False);out=a.out.resolve();binary=out/'mock';subprocess.run(['cc','-O0','-g','-fno-pie','-no-pie',str(BASE/'warmup_override_mock.c'),'-o',str(binary)],check=True)
 symbols={line.split()[2]:int(line.split()[0],16) for line in subprocess.check_output(['nm',str(binary)],text=True).splitlines() if len(line.split())==3 and all(c in '0123456789abcdefABCDEF' for c in line.split()[0])};data=binary.read_bytes();assert data[:4]==b'\x7fELF'
 phoff=struct.unpack_from('<Q',data,32)[0];phsize,phnum=struct.unpack_from('<HH',data,54)
 def raw(address,count):
  for n in range(phnum):
   kind,flags,offset,va,_,filesz,_,_=struct.unpack_from('<IIQQQQQQ',data,phoff+n*phsize)
   if kind==1 and va<=address and address+count<=va+filesz:return data[offset+address-va:offset+address-va+count]
  raise AssertionError('Address not mapped')
 token=out/'token.py';token.write_text((BASE/'gdb_token_observer.py').read_text());override=out/'override.py';override.write_text((BASE/'gdb_warmup_override.py').read_text());site=raw(symbols['warmup_override_site'],15);call=raw(symbols['warmup_after_forget_site']-5,5);assert call[0]==0xe8
 config={'output':str(out),'original_context':4096,'warmup_context':1024,'override_location':'(unsigned long)&warmup_override_site','site_bytes':site.hex(),'engine_expr':'(unsigned long)&engine','settings_expr':'(unsigned long)&settings_context','settings_context_offset':0,'engine_bytes':0x4200,'original_site':'CPU mock local_lengths','after_forget_location':'*warmup_after_forget_site','forget_replace_location':'(unsigned long)&warmup_after_forget_site','original_forget_return_site':'CPU mock forget return','forget_call_bytes':call.hex(),'token_source':str(token),'token_config':{'output':str(out),'executable_sha256':hashlib.sha256(data).hexdigest(),'handle_location':'*handle','engine_fields':False}}
 script=out/'test.gdb';script.write_text('set pagination off\nset confirm off\nstart\nhbreak placeholder1\nhbreak placeholder2\nhbreak placeholder3\nhbreak *warmup_override_site\ncommands\nsilent\npython\nnamespace={}\nexec(compile('+repr(override.read_text())+','+repr(str(override))+',"exec"),namespace)\nnamespace["apply"]('+repr(config)+')\nend\ncontinue\nend\ncontinue\n')
 run=subprocess.run(['gdb','-q','-batch','-x',str(script),'--args',str(binary)],capture_output=True,text=True,timeout=30);(out/'stdout.log').write_text(run.stdout);(out/'stderr.log').write_text(run.stderr);assert run.returncode==0,run.stderr
 result=json.loads((out/'warmup-override.json').read_text());assert result['before']==4096 and result['after']==1024 and result['derived_prompt_lengths']==[624,824];assert result['normal_forget_completed'] and result['settings_context_after_forget']==4096 and result['enabled_hardware_slots_after_handoff']==4
 assert result['engine_snapshot_sha256_before']==result['engine_snapshot_sha256_after'];assert result['settings_snapshot_sha256_before']==result['settings_snapshot_sha256_after'];assert not(out/'warmup-override-error.json').exists();assert not(out/'token-observer-error.json').exists()
 tokens=[json.loads(line) for line in(out/'accepted-tokens.jsonl').read_text().splitlines()];assert [r['token_id'] for r in tokens]==[100,101,102]
 receipt={'passed':True,'gpu_used':False,'scope':'CPU mock only; audited one-time register adapter, normal forget return and exact four-slot handoff to record-only accepted token capture','override':result,'accepted_tokens':[r['token_id'] for r in tokens]};(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
if __name__=='__main__':main()
