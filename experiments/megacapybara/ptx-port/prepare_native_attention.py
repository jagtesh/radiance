#!/usr/bin/env python3
"""Prepare explicit attention fallbacks; no GPU execution.

Requires an explicit host adapter selecting 65536 shared bytes instead of the
native67584 for this entry. All library symbols are retained. With
--all-ldmatrix, other entries also receive missing x2-transposed load lowering.
"""
import argparse,hashlib,json,lzma
from pathlib import Path
from migrate_ptx import entry_spans,module_text
from compact_attn_shared import compact
from lower_ldmatrix import lower


def sha(data):return hashlib.sha256(data).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--runtime-dir',type=Path,required=True);ap.add_argument('--all-ldmatrix',action='store_true',help='Lower missing x2-transposed loads in every entry, retaining all module symbols');args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);args.runtime_dir.mkdir(parents=True,exist_ok=False)
    recovered=Path(__file__).parents[1]/'recovered-full-v1.38';name='full-018.ptx.xz'
    manifest=json.loads((recovered/'manifest.json').read_text());raw=(recovered/name).read_bytes()
    expected=next(m['sha256'] for m in manifest['ptx_modules'] if m['file']==name);assert sha(raw)==expected
    original=module_text(recovered,name);spans=entry_spans(original)
    symbol,start,end=next(t for t in spans if '18attn_verify_kernelILi0ELi0EE' in t[0])
    body,counts=compact(original[start:end])
    if args.all_ldmatrix:
        changed,n=lower(original[:start]+body+original[end:])
        assert n>=64
    else:
        body,n=lower(body);assert n==64
        changed=original[:start]+body+original[end:]
    assert len(entry_spans(changed))==len(spans)
    plain=args.runtime_dir/'full-018.ptx';plain.write_text(changed)
    archive=args.out/'full-018.ptx.xz';compressed=lzma.compress(changed.encode());archive.write_bytes(compressed)
    report=dict(kernel_executed=False,instructions_changed=True,original_compressed_sha256=sha(raw),original_ptx_sha256=sha(original.encode()),replacement=str(plain.resolve()),replacement_sha256=sha(changed.encode()),archive=str(archive),archive_sha256=sha(compressed),symbol=symbol,shared_bytes_before=67584,shared_bytes_after=65536,shared_address_rewrites=counts,ldmatrix_instructions_lowered=n,all_other_entries_unchanged=not args.all_ldmatrix,other_entry_changes='x2-transposed instruction lowering only' if args.all_ldmatrix else 'none',f16_mma_instructions_retained=128,source_sha256={str(p):sha(p.read_bytes()) for p in (Path(__file__),Path(__file__).with_name('compact_attn_shared.py'),Path(__file__).with_name('lower_ldmatrix.py'))})
    (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(replacement=str(plain),sha256=report['replacement_sha256'])))


if __name__=='__main__':main()
