#!/usr/bin/env python3
"""Summarize a completed native trace without treating API success as inference."""
import argparse, collections, gzip, hashlib, json, re
from pathlib import Path

ap=argparse.ArgumentParser()
ap.add_argument('directory',type=Path)
args=ap.parse_args()
source=args.directory/'stderr.log'
errors=collections.Counter();lookups=[];overrides=[];tensor=[];failures=[];compat_lookups=[];launch_errors=[];producers=[];executed=[]
digest=hashlib.sha256();bytes_=0
with source.open('rb') as raw, gzip.open(args.directory/'stderr.log.gz','wb') as archive:
    for line in raw:
        archive.write(line);digest.update(line);bytes_+=len(line)
        text=line.decode(errors='replace').rstrip()
        match=re.search(r'\[ZLUDA_TRACE\] ([^ (]+).* -> (CUDA_ERROR_\w+)',text)
        if match:errors[(match[1],match[2])]+=1
        if 'cuLibraryGetKernel(' in text:
            match=re.search(r'name: "([^"]+)"\) -> (CUDA_\w+)',text)
            if match:lookups.append(dict(symbol=match[1],result=match[2]))
        if '[MC_PTX_OVERRIDE]' in text:overrides.append(text)
        if '[MC_TENSOR]' in text:tensor.append(text)
        if '[MC_PRODUCER]' in text:producers.append(text)
        if '[MC_KERNEL_LOOKUP]' in text:compat_lookups.append(text)
        if '[MC_LAUNCH_ERROR]' in text:launch_errors.append(text)
        if '[MC_KERNEL_EXEC]' in text:executed.append(text)
        if 'GPU step failed' in text:failures.append(text)
summary=dict(raw_trace_sha256=digest.hexdigest(),raw_trace_bytes=bytes_,
             compressed_trace='stderr.log.gz',
             error_counts=[dict(api=a,result=r,count=n) for (a,r),n in errors.most_common()],
             kernel_lookups=lookups,library_overrides=overrides,tensor_diagnostics=tensor,
             compatibility_kernel_lookups=compat_lookups,compatibility_launch_errors=launch_errors,
             producer_diagnostics=producers,
             successful_kernel_routes=executed,
             scheduler_failures=failures,
             inference_correctness='See native response and receipt; API success is not a correctness gate.')
(args.directory/'trace-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(dict(error_calls=sum(errors.values()),kernel_lookups=len(lookups),scheduler_failures=len(failures))))
