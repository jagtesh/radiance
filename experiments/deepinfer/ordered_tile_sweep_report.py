#!/usr/bin/env python3
"""Strict offline report for the --sweep remaining-MXFP4-projection fixture."""
import argparse
import hashlib
import json
import math
from pathlib import Path

MODES = ['baseline', 'lds'] + [f'bk{bk}_nt{nt}_lds{lds}' for bk in (64,128) for nt in (1,2) for lds in (0,1)]

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None

def analyze(root):
    errors=[]
    def check(ok, why):
        if not ok: errors.append(why)
    inv=json.loads((root/'invocation.json').read_text())
    rows=[json.loads(s) for s in (root/'measurements.jsonl').read_text().splitlines() if s.strip()]
    by=lambda kind:[r for r in rows if r.get('kind')==kind]
    check(inv.get('ok') is True and inv.get('returncode')==0, 'completed successful invocation required')
    check('--sweep' in inv.get('command',[]), 'invocation must request --sweep')
    meta=by('metadata'); sweep=by('sweep_metadata'); weights=by('weight')
    check(len(meta)==1 and meta[0].get('weights')==7 and meta[0].get('all_weights') is False, 'expected bounded seven-weight inventory')
    check(len(sweep)==1 and sweep[0].get('enabled') is True and sweep[0].get('modes')==10 and sweep[0].get('ks_policy')=='original_auto_unchanged', 'unexpected sweep policy')
    names=[r.get('name') for r in weights]
    check(len(names)==7 and len(set(names))==7, 'seven unique weights required')
    check(all(type(r.get(k)) is int and r[k]>0 for r in weights for k in ('N','K','weight_bytes')), 'invalid weight shapes or sizes')
    check(len(meta)==1 and sum(w['weight_bytes'] for w in weights)==meta[0].get('weight_bytes'), 'weight bytes mismatch')
    prior=by('correctness'); exact=by('sweep_correctness')
    expected={(n,m) for n in names for m in range(1,9)}
    check(len(prior)==56 and {(r.get('weight'),r.get('M')) for r in prior}==expected, 'prior correctness coverage missing/duplicate')
    expected_sweep={(n,m,mode) for n,m in expected for mode in MODES[1:]}
    check(len(exact)==504 and {(r.get('weight'),r.get('M'),r.get('mode')) for r in exact}==expected_sweep, 'nine-candidate correctness coverage missing/duplicate')
    check(all(r.get('patterns')==4 and r.get('bf16_byte_parity') is True for r in prior+exact), 'nonexact or missing four-pattern comparison')
    check(not by('rejected'), 'fixture rejected candidate')
    tables={}
    for kind, hot in [('timing',False),('per_weight_timing',True)]:
        rr=by(kind)
        keys=[((r.get('weight'),) if hot else ())+ (r.get('M'),r.get('mode')) for r in rr]
        want={(n,m,mode) for n in names for m in range(1,9) for mode in MODES} if hot else {(m,mode) for m in range(1,9) for mode in MODES}
        check(len(keys)==len(want) and set(keys)==want, kind+' coverage missing/duplicate')
        check(all(type(r.get('us_per_projection')) in (int,float) and math.isfinite(r['us_per_projection']) and r['us_per_projection']>0 and r.get('exact') is True for r in rr),kind+' invalid latency/exact flag')
        lookup=dict(zip(keys,rr)); comparisons=[]
        for key,r in lookup.items():
            if key[-1]=='baseline': continue
            base=lookup.get(key[:-1]+('baseline',))
            if base and r.get('us_per_projection',0)>0:
                a=base['us_per_projection']; b=r['us_per_projection']
                comparisons.append(dict(weight=r.get('weight'),M=r['M'],mode=r['mode'],baseline_us=a,candidate_us=b,candidate_over_baseline=b/a,latency_change_percent=(b/a-1)*100))
        tables[kind]=comparisons
    source=Path(__file__).with_name('native_mxfp4_projection.cpp')
    proof={str(p.resolve()):digest(p) for p in [root/'invocation.json',root/'measurements.jsonl',root/'stderr.log',source,Path(__file__)]}
    return dict(valid=not errors,errors=errors,invocation=inv,metadata=meta,sweep_metadata=sweep,weights=weights,
                expected_sweep_pattern_checks=2016,validated_sweep_pattern_checks=sum(r.get('patterns',0) for r in exact if r.get('bf16_byte_parity') is True),
                expected_prior_pattern_checks=224,validated_prior_pattern_checks=sum(r.get('patterns',0) for r in prior if r.get('bf16_byte_parity') is True),
                aggregate=tables['timing'],hot_per_weight=tables['per_weight_timing'],proof_sha256=proof,
                scope='Seven distinct-shape actual-weight sample; synthetic BF16 activations; nine candidates, fixed original auto KS; component timings only. M is speculative rows, not hosted sessions.')

def markdown(d):
    lines=['# Remaining-projection tile sweep','',f"Validation: **{'PASS' if d['valid'] else 'FAIL'}**. Sweep checks {d['validated_sweep_pattern_checks']}/2016 plus prior LDS checks {d['validated_prior_pattern_checks']}/224.",'',d['scope'],'','Command: `'+ ' '.join(d['invocation'].get('command',[]))+'`','', 'Source, raw JSONL, invocation and report hashes are in analysis.json. Invocation includes artifact hashes.']
    if not d['valid']:return '\n'.join(lines+['','Errors: '+repr(d['errors'])])+'\n'
    lines+=['','## Aggregate seven-weight rounds','','Negative latency change is faster. Ratios compare candidate latency to baseline.','','| M | Candidate | Ratio | Latency change |','|---|---|---:|---:|']
    for r in d['aggregate']:
        if r['M'] in (1,8):lines.append(f"| {r['M']} | {r['mode']} | {r['candidate_over_baseline']:.4f} | {r['latency_change_percent']:+.2f}% |")
    lines+=['','## Hot repeated single-weight M8','','| Weight | Candidate | Ratio | Latency change |','|---|---|---:|---:|']
    for r in d['hot_per_weight']:
        if r['M']==8:lines.append(f"| {r['weight']} | {r['mode']} | {r['candidate_over_baseline']:.4f} | {r['latency_change_percent']:+.2f}% |")
    bk64=[r['latency_change_percent'] for r in d['aggregate'] if r['mode'].startswith('bk64')]
    nt2=[r['latency_change_percent'] for r in d['aggregate'] if r['mode'].startswith('bk128_nt2')]
    best=min((r for r in d['hot_per_weight'] if r['M']==8),key=lambda r:r['latency_change_percent'])
    lines+=['',f"Across M1..8, BK64 aggregate latency increases {min(bk64):.2f}–{max(bk64):.2f}%; BK128 NT2 increases {min(nt2):.2f}–{max(nt2):.2f}%. Yet hot M8 {best['weight']} with {best['mode']} is {-best['latency_change_percent']:.2f}% faster."]
    lines+=['','BK64 aggregate rounds regress even where a hot individual projection improves. NT2 hot results also differ from aggregate rounds. Repeated single-weight cache behavior cannot predict streaming serving behavior. **Do not select hot-weight winners for production from this sweep.** Aggregate rounds also remain a component workload, not a full-model result.','', 'The selected seven weights are a bounded distinct-shape sample, not all production projections. These independent changes do not establish cumulative gain. A single invocation provides no repeat or significance estimate.']
    return '\n'.join(lines)+'\n'

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    try:d=analyze(a.root)
    except Exception as exc:d=dict(valid=False,errors=[str(exc)])
    (a.root/'analysis.json').write_text(json.dumps(d,indent=2)+'\n')
    (a.root/'README.md').write_text(markdown(d) if 'invocation' in d else '# Tile sweep\n\nFAIL: '+repr(d['errors'])+'\n')
    print(json.dumps({k:d[k] for k in ('valid','errors')}))
    return 0 if d['valid'] else 1
if __name__=='__main__':raise SystemExit(main())
