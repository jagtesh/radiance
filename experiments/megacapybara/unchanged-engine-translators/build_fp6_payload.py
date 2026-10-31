#!/usr/bin/env python3
"""Replace only four small FP6 GEMV bodies in the existing corrected module015.

The genuine model and original executable remain unchanged. Other entry bytes,
non-entry declarations and repaired FP4/FP8 bodies remain byte-identical.
Scalar reconstruction retains native packing,11arguments and split-K outputs.
Whole-kernel gates must pass before this payload is selected for native use.
"""
import argparse,hashlib,json,lzma,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/'ptx-port'))
from lower_fp6_gemv import reconstruct
from migrate_ptx import entry_spans

def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,required=True);ap.add_argument('--plain',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(exist_ok=False,parents=True)
 raw=a.base.read_bytes();source=raw.decode();spans=entry_spans(source);chunks=[];cursor=0;changes=[]
 for symbol,start,end in spans:
  if not re.search(r'14mx_gemv_kernelILNS0_8MxFormatE[23]ELi[12]EE',symbol):continue
  replacement=reconstruct(source[start:end],symbol).rstrip();chunks += [source[cursor:start],replacement];cursor=end
  changes.append(dict(symbol=symbol,original_entry_sha256=sha(source[start:end].encode()),replacement_entry_sha256=sha(replacement.encode())))
 assert len(changes)==4;chunks.append(source[cursor:]);output=''.join(chunks);after=entry_spans(output);assert [n for n,_,_ in after]==[n for n,_,_ in spans]
 changed={v['symbol'] for v in changes}
 for old,new in zip(spans,after):
  if old[0] not in changed:assert source[old[1]:old[2]]==output[new[1]:new[2]]
 # Removing all entries must yield exactly the original non-entry text.
 def outside(text,items):
  parts=[];cursor=0
  for _,start,end in items:parts.append(text[cursor:start]);cursor=end
  return ''.join(parts+[text[cursor:]])
 assert outside(source,spans)==outside(output,after)
 a.plain.write_text(output);(a.out/'full-015-fp6-scalar.ptx.xz').write_bytes(lzma.compress(output.encode()))
 report=dict(scope=__doc__,model_bytes_changed=False,engine_bytes_changed=False,base_path=str(a.base),base_sha256=sha(raw),original_fatbin_sha256=sha(Path('/tmp/mc-unchanged-translators/fatbins/fatbin-15.bin').read_bytes()),replacement_path=str(a.plain),replacement_sha256=sha(output.encode()),replacement_bytes=len(output.encode()),changed_entries=changes,all_other_entries_byte_identical=True,all_non_entry_declarations_byte_identical=True,generator_sha256=sha(Path(__file__).read_bytes()),scalar_reconstruction_sha256=sha((Path(__file__).parents[1]/'ptx-port/lower_fp6_gemv.py').read_bytes()))
 (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
