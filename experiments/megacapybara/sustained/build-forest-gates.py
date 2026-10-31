#!/usr/bin/env python3
"""Build isolated forest integration gates while no GPU benchmark holds the lock."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import shutil

ROOT=Path(__file__).resolve().parents[3]

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args();out=args.out.resolve()
    with open('/tmp/radiance-gpu-experiments.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out.mkdir(parents=True,exist_ok=False)
        reference=subprocess.check_output(['git','rev-parse','b0105c8f'],cwd=ROOT,text=True).strip()
        (out/'selector_pairs_reference.hip').write_bytes(subprocess.check_output(
            ['git','show',f'{reference}:experiments/megacapybara/ptx-port/selector_pairs.hip'],cwd=ROOT))
        tasks=[('native-lattice','experiments/megacapybara/mcproto/lattice_probe.hip'),
               ('reference-lattice',str(out/'selector_pairs_reference.hip')),
               ('shared-lattice','experiments/megacapybara/ptx-port/selector_pairs.hip'),
               ('tree-attn-compact','experiments/megacapybara/mcproto/tree_attn_probe.hip'),
               ('forest-builder-law','experiments/megacapybara/mcproto/forest_builder_law_probe.hip'),
               ('forest-support','experiments/megacapybara/ptx-port/forest_support.hip')]
        def build(task):
            name,source=task
            cmd=['/opt/rocm/core-10.0/bin/hipcc','-O3','-std=c++20','--offload-arch=gfx1201',
                 '-fPIC','-shared','-Iabi','-Ilibr4d',source,'-o',str(out/(name+'.so'))]
            result=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
            (out/(name+'.log')).write_text(result.stdout+result.stderr)
            return {'name':name,'command':cmd,'returncode':result.returncode}
        with ThreadPoolExecutor(max_workers=2) as pool:commands=list(pool.map(build,tasks))
        files=[Path(source) if Path(source).is_absolute() else ROOT/source for _,source in tasks]
        files += [ROOT/'experiments/megacapybara/ptx-port/selector_pairs_body.hpp',
                  ROOT/'experiments/megacapybara/ptx-port/forest_proposal.h',
                  ROOT/'experiments/megacapybara/mcproto/rrs_probe.hip',
                  ROOT/'core/sched/forest.h',
                  ROOT/'libr4d/r4d_attn_decode_h256_gqa6.hip',
                  ROOT/'libr4d/r4d_attn_prefill_h256_gqa6.hip',Path(__file__)]
        snapshots=out/'sources';snapshots.mkdir()
        for source in files:shutil.copy2(source,snapshots/source.name)
        files += list(out.glob('*.so'))
        receipt={'passed':all(x['returncode']==0 for x in commands),'reference_commit':reference,
                 'commands':commands,'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.exists()}}
        (out/'build.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps({'passed':receipt['passed'],'out':str(out)}))
        if not receipt['passed']:raise SystemExit(1)

if __name__=='__main__':main()
