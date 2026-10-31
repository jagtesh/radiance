#!/usr/bin/env python3
"""Classify captured native GEMV values without attributing upstream NaNs to MMA."""
import argparse, collections, hashlib, json, math, re, struct
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path);args=ap.parse_args()
lines=(args.directory/'stderr.log').read_text(errors='replace').splitlines()
bad=[s for s in lines if ('[MC_TENSOR] scan=' in s and re.search(r'nonfinite=[1-9]',s))
     or ('[MC_PRODUCER] scan=' in s and re.search(r'(?:nonfinite|quant_nan|scale_nan)=[1-9]',s))]
report=dict(first_bad_line=bad[0] if bad else None,files={})
for path in sorted((args.directory/'tensor').glob('*.bin')):
    data=path.read_bytes();row=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    if '-f32' in path.name:
        bits=[v[0] for v in struct.iter_unpack('<I',data)]
        row.update(nonfinite=sum((v&0x7f800000)==0x7f800000 for v in bits),
                   first_values=[v[0] if math.isfinite(v[0]) else str(v[0])
                                 for v in struct.iter_unpack('<f',data[:64])])
    else:
        row['histogram']={str(k):v for k,v in sorted(collections.Counter(data).items())}
        if 'scale' in path.name:row['ue8m0_nan_codes']=data.count(255)
        if 'x-fp8' in path.name:row['e4m3_nan_codes']=sum((v&127)==127 for v in data)
    report['files'][path.name]=row
(args.directory/'tensor-summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(captures=len(report['files']),first_bad=bool(bad))))
