#!/usr/bin/env python3
"""Scan source checkpoint float/scale encodings, without initializing a GPU."""
import argparse, hashlib, json, struct
from pathlib import Path
import numpy as np
from match_gemv_weights import metadata


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--model',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    meta,hsha,msha=metadata(args.model);rows=[];total_bytes=0
    with args.model.open('rb') as f:
        for b in meta['blobs']:
            kind,fmt=b['kind'],b.get('format')
            if kind=='mx_scales':dtype,mask,code=np.dtype('u1'),255,255
            elif kind=='mx_weights' and fmt=='e4m3':dtype,mask,code=np.dtype('u1'),127,127
            elif kind=='f32':dtype,mask,code=np.dtype('<u4'),0x7f800000,0x7f800000
            elif kind=='bf16':dtype,mask,code=np.dtype('<u2'),0x7f80,0x7f80
            else:continue
            assert b['size']%dtype.itemsize==0
            count=0;first=None;cursor=0;low=None;high=None;max_abs_bits=0;f.seek(b['offset'])
            while cursor<b['size']:
                data=f.read(min(8*1024*1024,b['size']-cursor));assert data
                v=np.frombuffer(data,dtype);bad=(v&mask)==code;n=int(bad.sum())
                if n and first is None:first=cursor//dtype.itemsize+int(np.flatnonzero(bad)[0])
                count+=n;cursor+=len(data)
                low=int(v.min()) if low is None else min(low,int(v.min()))
                high=int(v.max()) if high is None else max(high,int(v.max()))
                if kind in ('f32','bf16'):
                    max_abs_bits=max(max_abs_bits,int((v& (0x7fffffff if kind=='f32' else 0x7fff)).max()))
            total_bytes+=cursor
            row=dict(name=b['name'],kind=kind,format=fmt,bytes=b['size'],elements=b['size']//dtype.itemsize,nonfinite_encoding_count=count,first_nonfinite_index=first,minimum_encoding=low,maximum_encoding=high)
            if kind in ('f32','bf16') and not count:
                bits=max_abs_bits if kind=='f32' else max_abs_bits<<16
                row['maximum_absolute_value']=struct.unpack('<f',struct.pack('<I',bits))[0]
            rows.append(row)
    report=dict(scope='Source checkpoint encodings only; not runtime tensor or VRAM integrity proof',model=str(args.model),model_bytes=args.model.stat().st_size,header_sha256=hsha,metadata_sha256=msha,scanner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scanned_bytes=total_bytes,nonfinite_encoding_count=sum(r['nonfinite_encoding_count'] for r in rows),blobs=rows,fp4_codes='All E2M1 codes are finite; their scales were scanned separately')
    args.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ('scanned_bytes','nonfinite_encoding_count')}))


if __name__=='__main__':main()
