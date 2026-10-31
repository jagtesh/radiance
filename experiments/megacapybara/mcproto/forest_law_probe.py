#!/usr/bin/env python3
"""Completed two-token law: shared GPU proposal ranking followed by recovered RRS.

Every trial is completed, including fallback draws. No conditioning on acceptance
or emitted length. This finite-law gate does not validate scheduler/tree state.
"""
import argparse
from array import array
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'experiments/megacapybara/ptx-port'))
from driver_probe import Driver


def packed(kind, values):
    return array(kind, values).tobytes()


def probabilities(logits):
    w = [math.exp(x-max(logits)) for x in logits]
    return [x/sum(w) for x in w]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plugin', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--trials', type=int, default=65536)
    args = ap.parse_args()
    if args.trials < 16384:
        ap.error('at least 16384 completed trials required')
    args.out.mkdir(parents=True, exist_ok=False)
    files = [Path(__file__), Path(__file__).with_suffix('.hip'), args.plugin,
             ROOT/'experiments/megacapybara/mcproto/rrs_probe.hip',
             ROOT/'experiments/megacapybara/ptx-port/forest_proposal.h']
    report = {'passed': False, 'scope': __doc__, 'checks': [],
              'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    driver = None
    try:
        driver = Driver(Path('/opt/rocm/core-10.0/lib/libamdhip64.so'), hip_mode=True)
        report['device'] = driver.name
        lib = c.CDLL(str(args.plugin.resolve()))
        lib.mc_law_propose.argtypes = [c.POINTER(c.c_uint64), c.c_int, c.c_int, c.c_void_p]
        lib.mcrrs_launch.argtypes = [c.POINTER(c.c_uint64), c.c_int, c.c_void_p]
        # Exactly representable logits, deliberately mismatched P and Q. The
        # second target/proposal distribution depends on the actual first token.
        p0 = [((i*7)%17-8)*.125 for i in range(16)]
        p1 = [[((i*5+prev*3)%19-9)*.125 for i in range(16)] for prev in range(16)]
        q0 = [((i*3)%13-6)*.25 for i in range(16)]
        q1 = [[((i*11+prev*7)%23-11)*.125 for i in range(16)] for prev in range(16)]
        expected = [a*b for a, row in zip(probabilities(p0), p1) for b in probabilities(row)]
        for width in (1, 2, 4):
            rng = random.Random(0x150+width)
            first = [0]*args.trials
            acceptance = []
            for step in range(2):
                begin = len(driver.allocations)
                targets = [p0 if step==0 else p1[t] for t in first]
                proposals = [q0 if step==0 else q1[t] for t in first]
                ordered = [sorted(range(16), key=lambda i:(-p[i], i)) for p in targets]
                raw = [packed('f', (p[i] if j<16 else 0 for p,ids in zip(targets,ordered)
                                   for j,i in enumerate(ids+list(range(112))))),
                       packed('i', (i for ids in ordered for i in ids+[0]*112)),
                       bytes(args.trials*16*8), packed('i', list(range(16))*args.trials),
                       packed('i', [-991]*(args.trials*16)),
                       packed('i', [16,16,width,-1]*args.trials),
                       packed('Q', (rng.getrandbits(64) for _ in range(args.trials*18))),
                       packed('i', [-991]*(args.trials*3)), bytes(args.trials*128*8)]
                ptr = [driver.allocate(v) for v in raw]
                scores = driver.allocate(packed('f', (x for row in proposals for x in row)))
                seeds = driver.allocate(packed('Q', (rng.getrandbits(64) for _ in range(args.trials))))
                proposal_args = (c.c_uint64*4)(scores.value,seeds.value,ptr[2].value,ptr[4].value)
                assert lib.mc_law_propose(proposal_args,args.trials,width,None)==0
                args_rrs = (c.c_uint64*9)(*(p.value for p in ptr))
                assert lib.mcrrs_launch(args_rrs,args.trials,None)==0
                driver.call('cuCtxSynchronize')
                values = [driver.read_checked(p) for p in ptr]
                for index in (0,1,3,5,6):
                    assert values[index]==raw[index], f'input mutation {index}'
                children=array('i');children.frombytes(values[4])
                out=array('i');out.frombytes(values[7])
                result=[];accepted=0
                for row in range(args.trials):
                    choices=children[row*16:row*16+width]
                    assert len(set(choices))==width, 'proposal sampled with replacement'
                    index,bonus,_=out[row*3:row*3+3]
                    assert -1<=index<width
                    token=choices[index] if index>=0 else bonus
                    assert 0<=token<16
                    result.append(token);accepted+=index>=0
                acceptance.append(accepted/args.trials)
                if step==0:
                    first=result
                else:
                    counts=[0]*256
                    for a,b in zip(first,result): counts[a*16+b]+=1
                while len(driver.allocations)>begin:
                    p,_,_=driver.allocations.pop();driver.call('cuMemFree_v2',p)
            z=[abs(n-args.trials*p)/math.sqrt(args.trials*p*(1-p)) for n,p in zip(counts,expected)]
            report['checks'].append({'children_per_parent': width, 'completed_sequences': args.trials,
                                     'observed_counts': counts, 'expected_probabilities': expected,
                                     'max_cell_standard_deviations': max(z), 'gate': 7,
                                     'accepted_fractions': acceptance})
            assert max(z)<7, f'completed-sequence law failed: {max(z)} standard deviations'
        report['passed']=True
    finally:
        if driver: driver.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed': True, 'completed_sequences': args.trials*3,
                      'max_cell_standard_deviations': max(v['max_cell_standard_deviations'] for v in report['checks'])}))


if __name__=='__main__':
    main()
