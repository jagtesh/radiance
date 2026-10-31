#!/usr/bin/env python3
"""Prepare explicit missing-load fallbacks in original drafter modules.

CPU preparation only. No whole-drafter validation or shared-resource adaptation
is implied; do not promote these payloads on the strength of this receipt.
"""
import argparse,hashlib,json,lzma
from pathlib import Path
from migrate_ptx import module_text,entry_spans
from lower_ldmatrix import lower


def sha(data):return hashlib.sha256(data).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--runtime-dir',type=Path,required=True);args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False);args.runtime_dir.mkdir(parents=True,exist_ok=False)
    recovered=Path(__file__).parents[1]/'recovered-full-v1.38';manifest=json.loads((recovered/'manifest.json').read_text())
    report=dict(scope=__doc__,kernel_executed=False,modules=[],source_sha256={str(p):sha(p.read_bytes()) for p in (Path(__file__),Path(__file__).with_name('lower_ldmatrix.py'))})
    for number in (9,10,16):
        name=f'full-{number:03d}.ptx.xz';raw=(recovered/name).read_bytes()
        assert sha(raw)==next(m['sha256'] for m in manifest['ptx_modules'] if m['file']==name)
        original=module_text(recovered,name);changed,count=lower(original);assert count==64
        before={n:original[a:b] for n,a,b in entry_spans(original)};after={n:changed[a:b] for n,a,b in entry_spans(changed)}
        assert before.keys()==after.keys();selected=[n for n in before if before[n]!=after[n]];assert len(selected)==1
        plain=args.runtime_dir/f'full-{number:03d}.ptx';plain.write_text(changed)
        compressed=lzma.compress(changed.encode());archive=args.out/(plain.name+'.xz');archive.write_bytes(compressed)
        report['modules'].append(dict(original_compressed_sha256=sha(raw),original_ptx_sha256=sha(original.encode()),replacement=str(plain.resolve()),replacement_sha256=sha(changed.encode()),archive=str(archive),archive_sha256=sha(compressed),entries_total=len(before),entries_changed=selected,ldmatrix_instructions_lowered=count,translated_and_loaded=False,whole_kernel_validated=False))
    (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(modules=len(report['modules']),kernel_executed=False)))


if __name__=='__main__':main()
