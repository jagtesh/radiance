#!/usr/bin/env python3
"""Prepare the tested capacity16 Q/K repair in the existing prefill payload.

Only one original unclustered multi entry changes. Existing fused prefill
substitutes, other entries and all non-entry declarations remain byte exact.
Preparation alone does not validate whole-module loading or native routing.
"""
import argparse,hashlib,json,lzma
from pathlib import Path
from compact_gdn_shared import compact
from migrate_ptx import entry_spans,isolate_module


def sha(data):return hashlib.sha256(data).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',type=Path,required=True);ap.add_argument('--plain',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    raw=args.base.read_bytes();source=raw.decode();spans=entry_spans(source)
    candidates=[(n,start,end) for n,start,end in spans if '28deltanet_verify_multi_kernelILi16ELb0E' in n]
    if len(candidates)!=1:raise ValueError('Expected a unique capacity16 unclustered entry')
    symbol,start,end=candidates[0]
    changed,repair=compact(isolate_module(source,symbol,spans));new_spans=entry_spans(changed)
    if len(new_spans)!=1 or new_spans[0][0]!=symbol:raise ValueError('Unexpected transformed module entries')
    _,a,b=new_spans[0];replacement=changed[a:b]
    output=source[:start]+replacement+source[end:];after=entry_spans(output)
    assert [n for n,_,_ in after]==[n for n,_,_ in spans]
    for old,new in zip(spans,after):
        if old[0]!=symbol:assert source[old[1]:old[2]]==output[new[1]:new[2]]
    assert isolate_module(output,symbol,after)==changed
    args.plain.write_text(output);(args.out/'full-012-forest16.ptx.xz').write_bytes(lzma.compress(output.encode()))
    report=dict(scope=__doc__,base_path=str(args.base),base_sha256=sha(raw),replacement_path=str(args.plain),replacement_sha256=sha(output.encode()),replacement_bytes=len(output.encode()),changed_symbol=symbol,all_other_entries_byte_identical=True,all_non_entry_declarations_byte_identical=True,isolated_component_payload_identical=True,repair=repair,generator_sha256=sha(Path(__file__).read_bytes()))
    (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
