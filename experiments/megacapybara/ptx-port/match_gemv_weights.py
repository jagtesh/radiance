#!/usr/bin/env python3
"""Identify a native matrix by its captured prefix and extract one source group.

This reads the original checkpoint, not VRAM. A match does not establish that
the complete GPU matrix remains byte-identical after startup.
"""
import argparse, hashlib, json, struct
from pathlib import Path


def sha(v):return hashlib.sha256(v).hexdigest()


def metadata(path):
    size=path.stat().st_size
    with path.open('rb') as f:
        header=f.read(144)
        # The genuine target and DFlash checkpoint use these two native headers;
        # both carry the same checked metadata offset/length fields here.
        if header[:8] not in (b'MEGACAP\0',b'INTBRR\0\0'):raise ValueError('Unsupported MegaCapybara checkpoint header')
        off,n=struct.unpack_from('<QQ',header,16)
        if not (144<=off<size and 0<n<=8*1024*1024 and off+n<=size):raise ValueError('Invalid metadata range')
        f.seek(off);raw=f.read(n)
    result=json.loads(raw)
    for b in result['blobs']:
        if b['offset']<0 or b['size']<0 or b['offset']+b['size']>size:raise ValueError('Invalid blob range')
    return result,sha(header),sha(raw)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',required=True,type=Path);ap.add_argument('--prefix',required=True,type=Path)
    ap.add_argument('--format',required=True,type=int,choices=(1,4));ap.add_argument('--rows',required=True,type=int)
    ap.add_argument('--k',required=True,type=int);ap.add_argument('--row',required=True,type=int)
    ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    if args.rows%16 or args.k%256 or not 0<=args.row<args.rows:raise ValueError('Unsupported shape/group')
    prefix=args.prefix.read_bytes()
    if not prefix:raise ValueError('Empty prefix cannot identify a matrix')
    meta,header_sha,meta_sha=metadata(args.model);blobs=meta['blobs'];matches=[]
    fmt={1:'e2m1',4:'e4m3'}[args.format]
    with args.model.open('rb') as f:
        for b in blobs:
            if b.get('kind')!='mx_weights' or b.get('format')!=fmt or b.get('rows')!=args.rows or b.get('cols')!=args.k or b['size']<len(prefix):continue
            f.seek(b['offset'])
            if f.read(len(prefix))==prefix:matches.append(b)
        if len(matches)!=1:raise ValueError(f'Expected a unique match; found {[b["name"] for b in matches]}')
        weight=matches[0];scale=next(b for b in blobs if b['name']==weight['name'][:-1]+'s')
        group=args.row//16;wb=16*args.k//(2 if args.format==1 else 1);sb=16*args.k//32
        if (group+1)*wb>weight['size'] or (group+1)*sb>scale['size']:raise ValueError('Group outside blob')
        f.seek(weight['offset']+group*wb);w=f.read(wb)
        f.seek(scale['offset']+group*sb);s=f.read(sb)
    args.out.mkdir(parents=True,exist_ok=False);(args.out/'weights.bin').write_bytes(w);(args.out/'scales.bin').write_bytes(s)
    report=dict(scope=__doc__,model=str(args.model),model_bytes=args.model.stat().st_size,header_sha256=header_sha,metadata_sha256=meta_sha,
                prefix_sha256=sha(prefix),prefix_bytes=len(prefix),weight_blob=weight,scale_blob=scale,first_row=group*16,
                weights_sha256=sha(w),scales_sha256=sha(s),gpu_group_bytes_compared=False)
    (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(blob=weight['name'],first_row=group*16,weights_bytes=len(w),scale_bytes=len(s))))


if __name__=='__main__':main()
