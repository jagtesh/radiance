#!/usr/bin/env python3
"""Map audited native launch submissions to recovered PTX entry/module names.

This inventories observed routes, not numerical correctness, GPU completion,
pipeline coverage percentages or throughput. Use capture-aware audit logs:
older observers may label graph-recording submissions as execution.
"""
import argparse,datetime,hashlib,json,lzma,re
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--log',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--recovered',type=Path,default=Path(__file__).parent/'recovered-full-v1.38')
    ap.add_argument('--interim',action='store_true',help='Snapshot of an ongoing run; not a final pipeline result')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    raw=args.log.read_bytes();log=raw.decode('utf-8',errors='replace')
    symbols=sorted(set(re.findall(r'^\[MC_KERNEL_EXEC\] real_rc=0 function=\S+ symbol=(\S+)',log,re.M)))
    if not symbols:raise ValueError('No capture-aware native entry-submission records found')
    owners={};source_hashes={};entry_total=0
    for path in sorted(args.recovered.glob('full-*.ptx.xz')):
        source_hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        with lzma.open(path,'rt') as stream:
            for line in stream:
                match=re.match(r'\s*(?:\.visible\s+)?\.entry\s+([^\s(]+)',line)
                if not match:continue
                entry_total+=1
                owners.setdefault(match[1],[]).append(path.name)
    entries=[dict(symbol=name,recovered_modules=owners.get(name,[])) for name in symbols]
    modules=sorted({module for entry in entries for module in entry['recovered_modules']})
    report=dict(scope=__doc__,recorded_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        interim=args.interim,log_path=str(args.log.resolve()),log_prefix_bytes=len(raw),
        log_prefix_sha256=hashlib.sha256(raw).hexdigest(),original_module_source_sha256=source_hashes,
        original_entry_total=entry_total,observed_unique_named_entries=len(entries),observed_modules=modules,
        entries=entries,unmapped_symbols=[entry['symbol'] for entry in entries if not entry['recovered_modules']],
        interpretation='Named launch submissions outside graph recording for capture-aware observers. Some named entries have explicitly replaced bodies; consult active payload manifest. This is not the fraction of inference implemented.')
    (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    (args.out/'observed-kernel-lines.log').write_text('\n'.join(line for line in log.splitlines() if line.startswith('[MC_KERNEL_EXEC]'))+'\n')
    print(json.dumps(dict(interim=args.interim,unique_entries=len(entries),modules=len(modules),unmapped=len(report['unmapped_symbols']))))


if __name__=='__main__':main()
