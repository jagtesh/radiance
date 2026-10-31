#!/usr/bin/env python3
"""Prepare pinned selective native-library replacements; no GPU execution."""
import argparse, hashlib, json, lzma, re
from pathlib import Path
from migrate_ptx import entry_spans, module_text
from lower_mxf import lower as lower_mxf
from lower_tf32 import lower as lower_tf32


def sha(data):return hashlib.sha256(data).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--runtime-dir',required=True,type=Path,help='Fresh directory for large plain PTX runtime payloads')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False);args.runtime_dir.mkdir(parents=True,exist_ok=False)
    recovered=Path(__file__).parents[1]/'recovered-full-v1.38'
    manifest=json.loads((recovered/'manifest.json').read_text())
    hashes={m['file']:m['sha256'] for m in manifest['ptx_modules']}
    report=dict(instructions_changed=True,kernel_executed=False,modules=[],source_sha256={str(p):sha(p.read_bytes()) for p in (Path(__file__),Path(__file__).with_name('lower_mxf.py'),Path(__file__).with_name('lower_tf32.py'))})
    for number in (15,19):
        name=f'full-{number:03d}.ptx.xz';raw=(recovered/name).read_bytes();assert sha(raw)==hashes[name]
        original=module_text(recovered,name);text=original;entries=[]
        if number==15:
            cursor=0;chunks=[]
            for symbol,start,end in entry_spans(text):
                chunks.append(text[cursor:start]);body=text[start:end]
                if re.search(r'14mx_gemv_kernelILNS0_8MxFormatE[1-4]ELi[12]EE',symbol):
                    before=body;body,count=lower_mxf(body)
                    entries.append(dict(symbol=symbol,mma_lowered=count,cache_hints_removed=before.count('ld.global.nc.L1::no_allocate.L2::cache_hint')-body.count('ld.global.nc.L1::no_allocate.L2::cache_hint')))
                chunks.append(body);cursor=end
            chunks.append(text[cursor:]);text=''.join(chunks);assert len(entries)==8
        else:
            text,count=lower_tf32(text);entries.append(dict(mma_lowered=count));assert count==492
        plain=args.runtime_dir/f'full-{number:03d}.ptx';plain.write_text(text)
        compressed=lzma.compress(text.encode());archive=args.out/(plain.name+'.xz');archive.write_bytes(compressed)
        report['modules'].append(dict(original=str(recovered/name),original_compressed_sha256=sha(raw),original_ptx_sha256=sha(original.encode()),replacement=str(plain.resolve()),replacement_sha256=sha(text.encode()),archive=str(archive),archive_sha256=sha(compressed),entries=entries))
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(modules=len(report['modules']),kernel_executed=False)))


if __name__=='__main__':main()
