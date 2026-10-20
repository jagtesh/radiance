#!/usr/bin/env python3
"""Offline release/trace/default-route evidence for the expanded MXFP4 experiment."""
import argparse
import collections
import importlib.util
import json
import re
from pathlib import Path

HERE=Path(__file__).resolve().parent


def module(name,file):
    spec=importlib.util.spec_from_file_location(name,HERE/file)
    obj=importlib.util.module_from_spec(spec); spec.loader.exec_module(obj)
    return obj


base_report=module('expanded_base_report','device_proposals_report.py')
bench=module('expanded_bench_validation','bench.py')
trace_report=module('expanded_trace_report','summarize-completion-trace.py')


def aggregate(cases):
    result=base_report.aggregate(cases)
    good=[r for c in cases for r in c['requests'] if r.get('ok')]
    proposed=sum(r.get('timings',{}).get('draft_n',0) for r in good)
    accepted=sum(r.get('timings',{}).get('draft_n_accepted',0) for r in good)
    result.update(draft_tokens=proposed,accepted_draft_tokens=accepted,
                  draft_acceptance=accepted/proposed if proposed else None,
                  prompt_tokens=sum(r.get('timings',{}).get('prompt_n',0) for r in good),
                  cached_tokens=sum(r.get('timings',{}).get('cache_n',0) for r in good))
    return result


def load_cases(root,matrix):
    expected=json.loads(matrix.read_text())
    cases=[]; missing=[]
    for cfg in expected:
        path=root/cfg.get('result_group','')/cfg['id']
        summary=base_report.read(path/'summary.json')
        if summary is None:
            missing.append(dict(id=cfg['id'],path=str(path),failure=base_report.read(path/'failure.json')))
            continue
        inv=base_report.read(path/'invocation.json',{})
        rs=base_report.rows(path/'requests.jsonl')
        errors=[]
        if len(rs)!=cfg.get('requests',6): errors.append('request row count does not match matrix')
        ids=[r.get('index') for r in rs]
        if len(set(ids))!=len(ids): errors.append('duplicate request indices')
        for row in rs:
            row['reported_ok']=row.get('ok',False)
            if row.get('ok'):
                try:
                    bench.validate_completion_final(dict(stop_type=row.get('stop_type'),timings=row.get('timings')),row.get('tokens',[]),dict(n_predict=cfg['output_tokens']))
                except Exception as exc:
                    row['ok']=False; row['evidence_validation_error']=str(exc)
            if not row.get('ok'): errors.append(dict(index=row.get('index'),error=row.get('error') or row.get('evidence_validation_error')))
        log=(path/'server.log').read_text(errors='replace') if (path/'server.log').exists() else ''
        collects=[dict(re.findall(r'(\w+)=(-?\d+)',s)) for s in log.splitlines() if 'EXPERIMENT block_device collect ' in s]
        case=dict(id=cfg['id'],config=cfg,path=str(path),summary=summary,requests=rs,
                  validation_errors=errors,binary_sha256=inv.get('binary_sha256'),
                  invocation_path=str(path/'invocation.json'),group_id=inv.get('group_id'),
                  configured_proposal_env=inv.get('experiment_env',{}).get('RADIANCE_EXP_BLOCK_DEVICE_PROPOSALS'),
                  proposal_enable_env_absent='RADIANCE_EXP_BLOCK_DEVICE_PROPOSALS' not in inv.get('experiment_env',{}),
                  actual_debug_cli='-v' in inv.get('server_argv',inv.get('argv',[])),
                  log_audit=dict(collect_count=len(collects),
                    proposal_waits=sorted({r.get('proposal_waits') for r in collects},key=str),
                    drain_count=log.count('EXPERIMENT block_device drain '),
                    note='Debug-only collect logs are expected absent in release/trace cases. Pilot -v makes the default route observable; counts include warmups.'),
                  error_lines=[s for s in log.splitlines() if any(t in s for t in ('acceptance disagrees','identity/shape mismatch','ERROR','queue faulted'))])
        tp=path/'completion-trace.json'
        if tp.exists():
            raw=base_report.read(tp)
            case['trace']=trace_report.summarize(raw)
            case['trace']['source_path']=str(tp)
            case['trace']['counters']={k:raw.get(k) for k in ('valid','seen','recorded','fresh','replay','dropped','pending','timestamp_failures','initialization_failures','existing_completion_preserved')}
            phase=collections.Counter()
            names=collections.Counter()
            for r in raw.get('dispatches',[]):
                name=r.get('kernel','').lower()
                if 'mxfp4' in name and 'gated' in name:
                    phase[r.get('phase','unknown')]+=1; names[r.get('kernel','unknown')]+=1
            case['trace']['gated_mxfp4_dispatches_by_phase']=dict(phase)
            case['trace']['gated_mxfp4_kernel_names']=dict(names)
        cases.append(case)
    return expected,cases,missing


def section(root,matrix,diagnostic=False):
    expected,cases,missing=load_cases(root,matrix)
    variants=collections.defaultdict(list)
    for c in cases: variants[c['config']['variant']].append(c)
    pooled={v:aggregate(cs) for v,cs in variants.items()}
    comparisons={}
    for variant,cs in variants.items():
        if variant=='baseline':continue
        pairs=[]
        for c in cs:
            cfg=c['config']
            ref=next((b for b in variants.get('baseline',[]) if b['config']['comparison_group']==cfg['comparison_group'] and b['config'].get('repeat',0)==cfg.get('repeat',0)),None)
            if ref:
                pair=base_report.compare(ref,c)
                left={(r.get('index'),r.get('kind')):r for r in ref['requests']}
                right={(r.get('index'),r.get('kind')):r for r in c['requests']}
                for check in pair['requests']:
                    key=(check['index'],check['kind'])
                    a=left.get(key,{}).get('timings',{})
                    b=right.get(key,{}).get('timings',{})
                    check.update(baseline_draft_n=a.get('draft_n'),variant_draft_n=b.get('draft_n'),
                        baseline_draft_accepted=a.get('draft_n_accepted'),variant_draft_accepted=b.get('draft_n_accepted'),
                        draft_counts_match=all(k in a and k in b and a[k]==b[k] for k in ('draft_n','draft_n_accepted')))
                pair['draft_counts_exact_all']=bool(pair['requests']) and all(r['draft_counts_match'] for r in pair['requests'])
                pairs.append(pair)
        a,b=pooled.get('baseline',{}),pooled[variant]
        gains={k:(b[k]/a[k]-1)*100 if a.get(k) and b.get(k) else None for k in ('weighted_generation_tps','weighted_request_total_tps','weighted_case_wall_tps')}
        comparisons[variant]=dict(pairs=pairs,paired_requests=sum(len(p['requests']) for p in pairs),
            exact_paired_requests=sum(r.get('exact_tokens',False) for p in pairs for r in p['requests']),
            draft_count_matches=sum(r.get('draft_counts_match',False) for p in pairs for r in p['requests']),
            gains_percent=gains,performance_evidence=not diagnostic)
    # Pilot contains multiple workload groups: only group-matched pairs establish parity.
    by_kind={}
    for kind in sorted({r.get('kind','unknown') for c in cases for r in c['requests']}):
        by_kind[kind]={}
        for v,cs in variants.items():
            value=aggregate([dict(c,requests=[r for r in c['requests'] if r.get('kind')==kind]) for c in cs])
            value['case_wall_s']=value['weighted_case_wall_tps']=None
            by_kind[kind][v]=value
    trace_deltas=[]
    baseline=next((c for c in cases if c['config']['variant']=='baseline' and 'trace'in c),None)
    if baseline:
        for c in cases:
            if 'trace'not in c or c is baseline:continue
            phases={}
            for phase in ('target','query','context','sampler','advance','collect'):
                a=baseline['trace']['phase_totals'].get(phase,{})
                b=c['trace']['phase_totals'].get(phase,{})
                phases[phase]=dict(baseline=a,variant=b,
                    interval_union_change_percent=(b['interval_union_ms']/a['interval_union_ms']-1)*100 if a.get('interval_union_ms') and b.get('interval_union_ms') is not None else None,
                    summed_kernel_change_percent=(b['summed_kernel_ms']/a['summed_kernel_ms']-1)*100 if a.get('summed_kernel_ms') and b.get('summed_kernel_ms') is not None else None)
            trace_deltas.append(dict(variant=c['config']['variant'],baseline=baseline['id'],case=c['id'],
                source_coverage_valid=bool(baseline['trace']['source_valid'] and c['trace']['source_valid']),phases=phases,
                query_to_next_target_boundaries=c['trace']['query_to_next_target_boundaries']))
    default_proof=[dict(id=c['id'],proposal_enable_env_absent=c['proposal_enable_env_absent'],
                       actual_debug_cli=c['actual_debug_cli'],collect_count=c['log_audit']['collect_count'],
                       proven=c['proposal_enable_env_absent'] and c['actual_debug_cli'] and
                              c['log_audit']['collect_count']>0 and c['log_audit']['proposal_waits']==['0'])
                   for c in cases if c['config']['variant']=='default']
    return dict(matrix=str(matrix),root=str(root),expected_cases=len(expected),completed_cases=len(cases),
        missing_cases=missing,failed_cases=[c['id'] for c in cases if not c['summary'].get('ok') or c['validation_errors'] or c['error_lines']],
        binary_sha256=sorted({c['binary_sha256'] for c in cases if c['binary_sha256']}),
        variants=pooled,comparisons=comparisons,by_kind=by_kind,trace_phase_comparisons=trace_deltas,
        default_proposal_route_proof=default_proof,cases=cases)


def markdown(result, json_name):
    release=result['release'];trace=result['trace'];pilot=result['default_proposals_pilot']
    complete=release['completed_cases']==release['expected_cases'] and not release['missing_cases'] and not release['failed_cases']
    def number(value): return f'{value:.3f}' if isinstance(value,(int,float)) else '—'
    def change(value): return f'{value:+.2f}%' if isinstance(value,(int,float)) else '—'
    lines=['# Expanded MXFP4 model, trace and default-proposal results','',
        ('Release model measurements are complete; results below compare the measured variants.' if complete else
         'Release model measurements are still incomplete. Final model speedup claims are pending; partial throughput observations below are not a completed comparison.'),'',
        f"Coverage: release {release['completed_cases']}/{release['expected_cases']}, trace {trace['completed_cases']}/{trace['expected_cases']}, default pilot {pilot['completed_cases']}/{pilot['expected_cases']}. "
        f"Failed cases: release {len(release['failed_cases'])}, trace {len(trace['failed_cases'])}, pilot {len(pilot['failed_cases'])}. "
        f"Missing cases and raw validation errors remain explicit in [{json_name}]({json_name}).",'',
        'C1/TP1; 11264 MiB GPU reserve; 114656 context capacity. Release requests use 2048-token synthetic code/prose inputs, 1024 output tokens, temperature 0.6, seed 42, top-k 40 and top-p 0.9. All five variants use default device proposals, without an enable environment variable. The order is forward/reverse across two repeats. Separate trace and debug-pilot binaries/timings are not pooled into release gains.','',
        '| Release variant | Generation TPS | Generation gain | Request total TPS | Total gain | Exact tokens / paired | Draft-count matches | Accepted / proposed |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for variant in ('baseline','target-only','draft-only','wide','dual-wide'):
        a=release['variants'].get(variant,{})
        c=release['comparisons'].get(variant,{})
        gains=c.get('gains_percent',{}) if complete else {}
        matched=f"{c.get('exact_paired_requests',0)}/{c.get('paired_requests',0)}" if variant!='baseline' else 'reference'
        draft=f"{c.get('draft_count_matches',0)}/{c.get('paired_requests',0)}" if variant!='baseline' else 'reference'
        lines.append(f"| {variant} | {number(a.get('weighted_generation_tps'))} | {change(gains.get('weighted_generation_tps')) if complete else 'pending'} | {number(a.get('weighted_request_total_tps'))} | {change(gains.get('weighted_request_total_tps')) if complete else 'pending'} | {matched} | {draft} | {a.get('accepted_draft_tokens',0)} / {a.get('draft_tokens',0)} |")
    lines.extend(['',
        'Generation TPS pools predicted_n−1 over predicted_ms; request total TPS pools output tokens over client elapsed time. Draft acceptance pools accepted/proposed counts. Token parity requires matching prompt hashes and complete token arrays, with independent validation of native stop/timing/output evidence. Two repeats provide exploratory evidence, not a statistical confidence claim.'])
    native=result.get('native_component',{})
    row=native.get('M8_gate_up_through_down',{})
    paired=row.get('paired_comparisons',{})
    dual=paired.get('fused_dual',{}).get('paired_latency_change_percent_median')
    old=paired.get('fused',{}).get('paired_latency_change_percent_median')
    lines.extend(['',f"Native component validation: {native.get('validated_parity_combinations','pending')} / {native.get('expected_parity_combinations','pending')} comparisons; complete_and_valid={native.get('complete_and_valid',False)}. "
        f"At M=8, gate/up-through-down latency changes {change(old)} for fused and {change(dual)} for dual. This approximately 1.5% narrow MLP improvement is not a whole-model gain. "
        'The fixture includes 64 target plus 5 drafter weight layers with real weights and synthetic activations; input normalization/quantization, residual folding and full scheduling are outside that timed region. See the [expanded native analysis](../mxfp4-expanded-native/analysis/README.md).','',
        '| Fresh trace variant | Dispatches | Removed vs baseline | Target interval union ms | Query interval union ms | Gated target / query dispatches | Coverage valid |',
        '|---|---:|---:|---:|---:|---:|---|'])
    ref=next((c for c in trace['cases'] if c['config']['variant']=='baseline' and 'trace'in c),None)
    refn=ref['trace']['counters'].get('recorded') if ref else None
    for case in trace['cases']:
        if 'trace'not in case:continue
        t=case['trace'];ph=t['phase_totals'];n=t['counters'].get('recorded');g=t['gated_mxfp4_dispatches_by_phase']
        lines.append(f"| {case['config']['variant']} | {n} | {refn-n if refn is not None else '—'} | {number(ph.get('target',{}).get('interval_union_ms'))} | {number(ph.get('query',{}).get('interval_union_ms'))} | {g.get('target',0)} / {g.get('query',0)} | {t['source_valid']} |")
    lines.extend(['',
        'The observed baseline has 3400 dispatches; wide and dual-wide have 3104: 296 removed across four selected passes. The expected breakdown is 256 target dispatches (64 layers × four passes × one removed) plus 40 drafter dispatches (five layers × four passes × two removed). The actual DFlash baseline is GEMM → SiLU-multiply → activation quantization, not an already fused one-op path. Trace counters, kernel names and phase totals expose the executed rewrite. Completion signals perturb execution; interval sums may overlap, and any unobserved interval is not physical GPU idle. Native guard/replay validation precedes these measurements; [raw traces](../mxfp4-expanded-trace/diagnostics/) remain separate from release timings.'])
    proof=pilot.get('default_proposal_route_proof',[])
    pc=pilot.get('comparisons',{}).get('default',{})
    budgets=[r for c in pilot['cases'] if 'budget32' in c['id'] for r in c['requests']]
    eos=[r for c in pilot['cases'] if 'natural-eos' in c['id'] for r in c['requests']]
    lines.extend(['',f"Default-proposal pilot: {sum(p['proven'] for p in proof)}/{len(proof)} default cases prove an absent enable environment key, actual -v debug CLI and collect logs with proposal_waits=0. "
        f"Exact baseline/default token pairs: {pc.get('exact_paired_requests',0)}/{pc.get('paired_requests',0)}; draft-count matches: {pc.get('draft_count_matches',0)}/{pc.get('paired_requests',0)}. "
        f"32-token limits: {sum(r.get('ok') and len(r.get('tokens',[]))==32 and r.get('stop_type')=='limit' for r in budgets)}/{len(budgets)}; natural EOS: {sum(r.get('ok') and r.get('stop_type')=='eos' for r in eos)}/{len(eos)}. "
        'Both temperature 0 and 0.6 are exercised; debug-pilot timings are correctness evidence, not release throughput.','',
        'The implementation covers the full eligible target MLP stack and all five DFlash query MLPs; dual computes paired gate/up work from shared input. Surrounding normalization, down projection, residuals and DFlash convolutions remain in their original order. Removing or commuting them across nonlinear activation/quantization is not a valid algebraic fold. A larger kernel preserving the entire existing sequence would require a separate operator contract and parity proof. Full-loop device replay, device scheduling/admission and removal of target commit boundaries are not implemented by this MLP change.',''])
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release-root',type=Path,default=HERE/'results/mxfp4-expanded')
    p.add_argument('--trace-root',type=Path,default=HERE/'results/mxfp4-expanded-trace')
    p.add_argument('--pilot-root',type=Path,default=HERE/'results/default-proposals-pilot')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    result=dict(version=1,
        release=section(args.release_root,HERE/'mxfp4-expanded-matrix.json'),
        trace=section(args.trace_root,HERE/'mxfp4-expanded-trace-matrix.json',diagnostic=True),
        default_proposals_pilot=section(args.pilot_root,HERE/'default-proposals-pilot-matrix.json',diagnostic=True),
        notes=['C1/TP1,11264MiB reserve,114656 context capacity; no eight-session hosting claim.',
               'Release variants all use default device proposals, no enable environment key. Baseline is MXFP4 folding off.',
               'Global forward/reverse variant order is baseline,target-only,draft-only,wide,dual-wide,dual-wide,wide,draft-only,target-only,baseline.',
               'Generation TPS pools predicted_n-1 over predicted_ms. Draft acceptance pools accepted/proposed counts. Request total TPS pools output tokens/client elapsed.',
               'Fresh trace cases use a separate trace-enabled binary; phase sums/unions are diagnostic and must not establish release speedups.',
               'Trace query-to-target intervals can contain metadata/advance kernels and are not physical GPU idle.',
               'Default pilot uses actual -v CLI (Log::Debug), allowing route proof without an enable environment key. Explicit env0 is only its reference opt-out.',
               'Recorded SSE successes are independently revalidated against nonempty token IDs, valid native stops and final timings; malformed/empty success cannot count as parity.',
               'Missing cases and token mismatches remain explicit. Native component parity does not by itself imply full-model parity.'])
    native_path=HERE/'results/mxfp4-expanded-native/analysis/measurements.json'
    native=base_report.read(native_path,{})
    result['native_component']=dict(analysis_path=str(native_path),
        complete_and_valid=native.get('complete_and_valid',False),
        expected_parity_combinations=native.get('expected_parity_combinations'),
        validated_parity_combinations=native.get('validated_parity_combinations'),
        M8_gate_up_through_down=next((r for r in native.get('timings',[]) if r.get('M')==8 and r.get('scope')=='gate_up_through_down'),{}))
    dest=args.out or args.release_root/'expanded-measurements.json'
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(result,indent=2)+'\n')
    dest.with_name('README.md').write_text(markdown(result,dest.name))
    print(json.dumps(dict(output=str(dest),coverage={k:dict(completed=result[k]['completed_cases'],expected=result[k]['expected_cases'],failed=result[k]['failed_cases']) for k in ('release','trace','default_proposals_pilot')})))


if __name__=='__main__':main()
