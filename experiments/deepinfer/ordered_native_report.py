#!/usr/bin/env python3
"""Offline component report for the five independent ordered native fixtures.

Requires a successful invocation and the fixture's complete expected correctness coverage.
A timing-only, partial, zero-case or missing-correctness run cannot become valid evidence.
"""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import re
import time

HERE=Path(__file__).resolve().parent
SOURCES={'05':'native_norm_gather.cpp','01':'native_mxfp4_projection.cpp','02':'native_fp8_head.cpp','03':'native_bf16_side.cpp','04':'native_gdn_state.cpp'}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None

def load(path):return json.loads(path.read_text()) if path.is_file() else None


def analyze(root,fixture):
    errors=[];pending=[]
    invocation_path=root/'invocation.json';raw_path=root/'measurements.jsonl'
    inv=load(invocation_path)
    if inv is None:pending.append('invocation.json missing: process completion not proven')
    elif inv.get('ok') is not True or inv.get('returncode')!=0:errors.append('invocation did not report ok=true and returncode=0')
    rows=[]
    if not raw_path.is_file():pending.append('measurements.jsonl missing')
    else:
        try:
            rows=[json.loads(s) for s in raw_path.read_text().splitlines() if s.strip()]
            if any(not isinstance(r,dict) for r in rows):raise ValueError('non-object JSONL record')
        except Exception as exc:errors.append('invalid JSONL: '+str(exc));rows=[]
    meta=[r for r in rows if r.get('kind')=='metadata']
    correct=[r for r in rows if r.get('kind')=='correctness']
    timings=[r for r in rows if r.get('kind') in ('timing','native_bf16_side_timing','native_gdn_state_timing')]
    weights=[r for r in rows if r.get('kind')=='weight']
    metadata=meta[0] if len(meta)==1 else {}
    expected_rows=expected_comparisons=validated=0
    scope={};unit=None;expected_timing=set();normalized=[]
    def require(condition,message):
        if not condition:errors.append(message)
    def positive(value):return type(value) is int and value>0
    def ms(values):return {r.get('M') for r in values}
    require(bool(correct),'missing correctness records')
    if fixture!='05':require(len(meta)==1,'expected exactly one metadata record')
    if fixture=='05':
        expected_rows=1;expected_comparisons=80;unit='us'
        require(len(correct)==1 and correct[0].get('cases')==80 and correct[0].get('bitwise_and_padding_parity') is True,'norm/gather needs all80 bitwise/padding cases')
        validated=correct[0].get('cases',0) if correct and correct[0].get('bitwise_and_padding_parity') is True else 0
        expected_timing={(n,mode) for n in (1,8,64,256,2048) for mode in ('baseline','fused')}
        scope=dict(description='Synthetic RMSNorm+gather versus selected-row fused RMSNorm, output_M=1; source_M is not session concurrency.',
            widths=[256,5120],source_rows=[1,8,64,256,2048],output_rows_correctness=[1,8],gain_dtypes=['BF16','F32'],padded_layouts=True,timing_width=5120,timing_output_rows=1)
        for r in timings:normalized.append(dict(r,M=r.get('source_rows'),latency_us=r.get('us')))
    elif fixture=='01':
        n=metadata.get('weights',0);positive_n=positive(n)
        require(positive_n,'metadata weights must be positive')
        expected_rows=(n*8 if positive_n else 0);expected_comparisons=expected_rows*4;unit='us_per_projection'
        names=[w.get('name') for w in weights]
        require(len(weights)==n and len(set(names))==len(names),'weight inventory missing/duplicate or count mismatch')
        require(all(positive(w.get('N')) and positive(w.get('K')) and positive(w.get('weight_bytes')) for w in weights),'invalid weight shape/bytes metadata')
        got={(r.get('weight'),r.get('M')) for r in correct}
        require(got=={(name,M) for name in names for M in range(1,9)} and len(got)==len(correct),'missing/duplicate weight×M correctness coverage')
        require(all(r.get('patterns')==4 and r.get('bf16_byte_parity') is True for r in correct),'projection correctness patterns/parity failed')
        validated=sum(r.get('patterns',0) for r in correct if r.get('bf16_byte_parity') is True)
        expected_timing={(M,mode) for M in range(1,9) for mode in ('baseline','lds')}
        scope=dict(description=metadata.get('scope'),selected_weights=n,selected_shapes=[dict(name=w.get('name'),N=w.get('N'),K=w.get('K'),weight_bytes=w.get('weight_bytes')) for w in weights],
            all_weights=metadata.get('all_weights'),weight_bytes=metadata.get('weight_bytes'),
            coverage_note='all_weights=false means a bounded distinct-shape sample (requested limit can be8; actual selected count is metadata.weights), not all model projections. Gate/up is excluded.')
        for r in timings:normalized.append(dict(r,latency_us=r.get(unit)))
    elif fixture=='02':
        require(positive(metadata.get('N')) and metadata.get('N',0)>=128 and positive(metadata.get('K')) and metadata.get('scale_encoding')=='FP8_block128x128_BF16','missing/invalid actual FP8 head shape/scale metadata')
        modes=['baseline','scale_lds']+(['aligned','aligned_scale_lds'] if metadata.get('aligned_variant') else [])
        expected_rows=8;expected_comparisons=8*3*3*(len(modes)-1);unit='us_per_head'
        require(ms(correct)==set(range(1,9)) and len(correct)==8,'head needs all M=1..8 correctness records')
        require(all(r.get('patterns')==3 and r.get('N_cases')==3 and r.get('candidate_modes')==len(modes)-1 and r.get('full_F32_byte_parity_and_guards') is True for r in correct),'head F32/guard/pattern/candidate coverage failed')
        validated=sum(r.get('patterns',0)*r.get('N_cases',0)*r.get('candidate_modes',0) for r in correct if r.get('full_F32_byte_parity_and_guards') is True)
        expected_timing={(M,mode) for M in range(1,9) for mode in modes}
        scope=dict(description='Actual stored FP8 target output-head weights and BF16 scales, synthetic activations; F32 output/row-tail/guard parity.',
            weight=metadata.get('weight'),N=metadata.get('N'),K=metadata.get('K'),weight_bytes=metadata.get('weight_bytes'),stride=metadata.get('stride'),padded_stride=metadata.get('padded_stride'),modes=modes,correctness_layout=metadata.get('correctness_layout','padded activation/output rows with guards'),timing_layout=metadata.get('timing_layout','padded activation/output rows; not production contiguous'),coverage_note='Correctness padded rows and timing layout are distinct. Compare serving only against production-contiguous timings; M is speculative tokens, not hosted sessions.')
        if metadata.get('timing_layout')=='production_contiguous_A_K_C_N':
            require(all(r.get('a_stride_elements')==metadata['K'] and r.get('c_stride_elements')==metadata['N'] and r.get('timing_layout')=='production_contiguous' for r in timings),'production-contiguous timing strides missing/mismatched')
        for r in timings:normalized.append(dict(r,latency_us=r.get(unit)))
    elif fixture=='03':
        n=metadata.get('layers',0);require(positive(n),'side projection layer count must be positive')
        require(metadata.get('N')==96 and metadata.get('K')==5120,'side projection metadata must identify actual N96 K5120 shape')
        expected_rows=10;expected_comparisons=(n*10*3 if positive(n) else 0);unit='us_per_layer'
        require(ms(correct)==set(range(1,10))|{16} and len(correct)==10,'side projection needs M1..9 and16 including fallback correctness')
        require(all(r.get('layers')==n and r.get('patterns')==3 and r.get('bf16_byte_mismatches')==0 and r.get('input_output_canaries') is True for r in correct),'BF16 side parity/canary/coverage failed')
        validated=sum(r.get('layers',0)*r.get('patterns',0) for r in correct if r.get('bf16_byte_mismatches')==0 and r.get('input_output_canaries') is True)
        expected_timing={(M,mode) for M in range(1,9) for mode in ('baseline','specialized')}
        scope=dict(description=metadata.get('scope'),selected_layers=n,N=metadata.get('N'),K=metadata.get('K'),
            coverage_note='M9 and16 check unchanged fallback correctness only; specialization timings cover M1..8. Reported selected layers do not prove all-layer coverage.')
        for r in timings:normalized.append(dict(r,latency_us=r.get(unit)))
    elif fixture=='04':
        n=metadata.get('layers',0);require(positive(n),'state layer count must be positive')
        require(metadata.get('tokens')==8 and metadata.get('state_fp32') is True and metadata.get('state_slots_per_layer')==2,'state metadata requires eight tokens, FP32 state and two state slots per layer')
        expected_rows=1;expected_comparisons=(n*8*2 if positive(n) else 0);unit='us_per_layer'
        require(len(correct)==1 and correct[0].get('layers')==n and correct[0].get('accepted_offsets')==8 and correct[0].get('modes')==3 and correct[0].get('full_state_factors_convstate_bf16_fp8_scales_byte_mismatches')==0 and correct[0].get('canaries') is True,'state needs all layers×8accepted offsets×2candidate modes with full-state/output/scale parity and canaries')
        validated=expected_comparisons if len(correct)==1 and not any('state needs' in s for s in errors) else 0
        expected_timing={(8,mode) for mode in ('baseline','store_nt_1','store_nt_2')}
        scope=dict(description=metadata.get('scope'),selected_layers=n,tokens=metadata.get('tokens'),state_fp32=metadata.get('state_fp32'),
            caveat=metadata.get('caveat'),coverage_note='Synthetic state at actual C1 shape; M=8 is query tokens, not eight hosted sessions. Following GEMM/cache and page-moving callers are outside fixture.')
        for r in timings:
            mode=r.get('store_nt');normalized.append(dict(r,M=8,mode='baseline' if mode==0 else f'store_nt_{mode}',latency_us=r.get(unit)))
    require(len(correct)==expected_rows,'correctness record count differs from expected')
    require(expected_comparisons>0 and validated==expected_comparisons,'zero/missing/incomplete validated comparison count')
    timing_keys=[(r.get('M'),r.get('mode')) for r in normalized]
    require(set(timing_keys)==expected_timing and len(timing_keys)==len(expected_timing),'timing modes/M coverage missing, duplicate or unexpected')
    require(all(type(r.get('latency_us')) in (int,float) and math.isfinite(r['latency_us']) and r['latency_us']>0 for r in normalized),'timings must be positive finite values')
    groups=collections.defaultdict(dict)
    for r in normalized:groups[r.get('M')][r.get('mode')]=r
    comparisons=[]
    for M,modes in sorted(groups.items(),key=lambda x:str(x[0])):
        baseline=modes.get('baseline',{})
        for mode,row in sorted(modes.items(),key=lambda x:str(x[0])):
            if mode=='baseline':continue
            a,b=baseline.get('latency_us'),row.get('latency_us')
            good=type(a) in (int,float) and type(b) in (int,float) and math.isfinite(a) and math.isfinite(b) and a>0 and b>0
            comparisons.append(dict(M=M,mode=mode,unit=unit,baseline_us=a,candidate_us=b,
                latency_change_percent=(b/a-1)*100 if good else None,
                speedup_percent=(a/b-1)*100 if good else None))
    audit=load(root/'scope-audit.json')
    valid=not pending and not errors
    return dict(version=1,scope_audit=audit,scope_audit_sha256=sha(root/'scope-audit.json'),fixture=fixture,status='valid' if valid else 'pending' if inv is None else 'invalid',valid=valid,
        pending=pending,errors=errors,expected_correctness_records=expected_rows,observed_correctness_records=len(correct),
        expected_comparisons=expected_comparisons,validated_comparisons=validated,scope=scope,metadata=meta,
        correctness_records=correct,weight_records=weights,timing_records=normalized,comparisons=comparisons,
        invocation=inv,proof=dict(jsonl_path=str(raw_path.resolve()),jsonl_sha256=sha(raw_path),invocation_sha256=sha(invocation_path),
            stderr_sha256=sha(root/'stderr.log'),fixture_source=str(HERE/SOURCES[fixture]),fixture_source_sha256=sha(HERE/SOURCES[fixture]),
            report_script_sha256=sha(Path(__file__))),generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        limitations=['Five ordered changes are independent component experiments, not cumulative gains. Never add their percentages.',
            'Negative latency change means faster. Positive speedup is baseline/candidate-1. No repeat/significance estimate is inferred from a single invocation.',
            'Native event/tape intervals are component measurements and may include submission gaps; they do not establish full-model throughput or physical GPU idle.',
            'Correctness counts are fixture comparison groups, not byte counts or full-model quality measurements.',
            'The report requires completed invocation evidence and full expected correctness coverage; provisional timings from pending/invalid runs are not validated improvements.'])


def markdown(d):
    lines=[f"# Ordered native component #{d['fixture']}",'',
        f"Status: **{d['status']}**. Correctness groups: {d['validated_comparisons']}/{d['expected_comparisons']}; records: {d['observed_correctness_records']}/{d['expected_correctness_records']}. See [analysis.json](analysis.json) for raw-file/source/invocation hashes and complete coverage checks.",'',
        'Scope: '+str(d['scope'].get('description','unknown'))+'.','',
        '| M / source rows | Candidate | Timing unit | Baseline µs | Candidate µs | Latency change |',
        '|---:|---|---|---:|---:|---:|']
    if d.get('scope_audit'):
        lines[2:2]=['**TIMING SCOPE AUDIT:** '+d['scope_audit'].get('reason','See scope-audit.json')+' Correctness coverage remains valid. See [scope-audit.json](scope-audit.json).','']
    if d['fixture']=='02':
        lines[2:2]=['Timing layout: `'+str(d['scope'].get('timing_layout'))+'`; correctness layout: `'+str(d['scope'].get('correctness_layout'))+'`.','']
    fmt=lambda v:f'{v:.3f}' if isinstance(v,(int,float)) else '—'
    for r in d['comparisons']:
        change=f"{r['latency_change_percent']:+.2f}%" if d['valid'] and r['latency_change_percent'] is not None else 'unvalidated'
        lines.append(f"| {r['M']} | {r['mode']} | {r['unit']} | {fmt(r['baseline_us'])} | {fmt(r['candidate_us'])} | {change} |")
    lines+=['','Negative latency change means faster. These disjoint component results are not whole-model gains and must not be summed. Correctness groups are not individual bytes or end-to-end model evaluations.','',
        d['scope'].get('coverage_note','Norm/gather source rows differ from selected output rows; representative timings select one valid row at width5120. Correctness includes invalid indices, padding and both gain dtypes.'),'']
    if d['scope'].get('selected_weights') is not None:lines.append(f"Selected real weights: {d['scope']['selected_weights']}; all_weights={d['scope'].get('all_weights')}; resident selected weight bytes={d['scope'].get('weight_bytes')}.")
    if d['pending']:lines+=['','Pending evidence: '+ '; '.join(d['pending'])+'.']
    if d['errors']:lines+=['','Validation issues: '+ '; '.join(d['errors'])+'.']
    lines+=['','Reproduce with `python3 experiments/deepinfer/ordered_native_report.py --root <ordered-XX-native>`. Native fixtures must be executed separately by the GPU coordinator; this script only reads saved results.','']
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--fixture',choices=sorted(SOURCES))
    args=p.parse_args();match=re.search(r'ordered-(\d\d)-native',str(args.root))
    fixture=args.fixture or (match[1] if match else None)
    if fixture not in SOURCES:p.error('Use a known ordered-XX-native root or supply --fixture')
    d=analyze(args.root,fixture);args.root.mkdir(parents=True,exist_ok=True)
    (args.root/'analysis.json').write_text(json.dumps(d,indent=2)+'\n');(args.root/'README.md').write_text(markdown(d))
    print(json.dumps({k:d[k] for k in ('fixture','status','expected_comparisons','validated_comparisons','pending','errors')}))


if __name__=='__main__':main()
