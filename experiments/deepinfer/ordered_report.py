#!/usr/bin/env python3
"""Self-contained, offline serving comparison for an explicit ordered experiment matrix.

Reads complete token arrays for comparisons, but stores only their checks/hashes in analysis.
Never launches inference, services or builds. Native component results are outside this report.
"""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import statistics
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def read(path,default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def row_errors(row,requested):
    errors=[]
    if not isinstance(row.get('kind'),str) or not row['kind']:errors.append('missing request kind')
    if not row.get('ok'):errors.append('request reported failure: '+str(row.get('error')))
    tokens=row.get('tokens')
    timing=row.get('timings')
    if not isinstance(tokens,list) or any(type(t)!=int for t in tokens):errors.append('invalid token array')
    if not row.get('prompt_sha256'):errors.append('missing prompt SHA256')
    if requested>0:
        if not tokens:errors.append('positive-output request has no token IDs')
        if not isinstance(timing,dict):errors.append('missing timing object')
        else:
            for key in ('prompt_n','prompt_ms','predicted_n','predicted_ms'):
                value=timing.get(key)
                if type(value) not in (int,float) or not math.isfinite(value) or value<0:errors.append('invalid timing '+key)
            if isinstance(timing.get('predicted_n'),(int,float)) and timing['predicted_n']<=0:errors.append('zero predicted_n')
    if row.get('stop_type') not in ('eos','limit','word'):errors.append('missing/error stop_type')
    elapsed=row.get('elapsed_s')
    if type(elapsed) not in (int,float) or not math.isfinite(elapsed) or elapsed<=0:errors.append('invalid client elapsed_s')
    return errors


def aggregate(rows):
    outputs=sum(len(r['tokens']) for r in rows)
    elapsed=sum(r['elapsed_s'] for r in rows)
    generation_s=sum(r['timings'].get('predicted_ms',0)/1000 for r in rows)
    generation_tokens=sum(max(0,r['timings'].get('predicted_n',0)-1) for r in rows)
    ttft=[r['ttft_ms'] for r in rows if type(r.get('ttft_ms')) in (int,float) and math.isfinite(r['ttft_ms'])]
    proposed=sum(r['timings'].get('draft_n',0) for r in rows)
    accepted=sum(r['timings'].get('draft_n_accepted',0) for r in rows)
    return dict(requests=len(rows),output_token_ids=outputs,elapsed_s=elapsed,generation_s=generation_s,
        generation_tokens_excluding_first=generation_tokens,
        weighted_generation_tps=generation_tokens/generation_s if generation_s else None,
        weighted_request_total_tps=outputs/elapsed if elapsed else None,
        median_ttft_ms=statistics.median(ttft) if ttft else None,ttft_observations=len(ttft),
        missing_ttft_observations=len(rows)-len(ttft),draft_tokens=proposed,accepted_draft_tokens=accepted,
        draft_acceptance=accepted/proposed if proposed else None,
        cached_tokens=sum(r['timings'].get('cache_n',0) for r in rows),
        prompt_tokens=sum(r['timings'].get('prompt_n',0) for r in rows),
        stop_types=dict(collections.Counter(r['stop_type'] for r in rows)))


def compare(reference,candidate):
    a={(r.get('index'),r.get('kind')):r for r in reference['_rows']}
    b={(r.get('index'),r.get('kind')):r for r in candidate['_rows']}
    checks=[]
    for key in sorted(set(a)|set(b),key=str):
        x,y=a.get(key),b.get(key)
        c=dict(index=key[0],kind=key[1],both_present=x is not None and y is not None)
        if x is not None and y is not None:
            xt,yt=x.get('tokens',[]),y.get('tokens',[])
            same_prompt=bool(x.get('prompt_sha256')) and x.get('prompt_sha256')==y.get('prompt_sha256')
            valid=not row_errors(x,reference['expected'].get('output_tokens',0)) and not row_errors(y,candidate['expected'].get('output_tokens',0))
            mismatch=next((i for i,(u,v) in enumerate(zip(xt,yt)) if u!=v),None)
            if mismatch is None and len(xt)!=len(yt):mismatch=min(len(xt),len(yt))
            draft_a={k:x.get('timings',{}).get(k) for k in ('draft_n','draft_n_accepted')}
            draft_b={k:y.get('timings',{}).get(k) for k in ('draft_n','draft_n_accepted')}
            c.update(valid_request_pair=valid,prompt_match=same_prompt,exact_tokens=bool(valid and same_prompt and xt==yt),
                reference_token_count=len(xt),variant_token_count=len(yt),first_token_mismatch=mismatch,
                reference_stop=x.get('stop_type'),variant_stop=y.get('stop_type'),
                draft_counts_reference=draft_a,draft_counts_variant=draft_b,
                draft_counts_match=valid and all(draft_a[k] is not None and draft_a[k]==draft_b[k] for k in draft_a))
        checks.append(c)
    return dict(reference=reference['id'],variant_case=candidate['id'],checks=checks,
        paired_requests=len(checks),exact_prompt_token_pairs=sum(c.get('exact_tokens',False) for c in checks),
        matching_draft_count_pairs=sum(c.get('draft_counts_match',False) for c in checks))


def compact_row(row,requested):
    tokens=row.get('tokens',[])
    return dict(index=row.get('index'),kind=row.get('kind'),reported_ok=row.get('ok'),
        validation_errors=row_errors(row,requested),prompt_sha256=row.get('prompt_sha256'),
        token_count=len(tokens) if isinstance(tokens,list) else None,
        token_array_sha256=hashlib.sha256(json.dumps(tokens,separators=(',',':')).encode()).hexdigest(),
        elapsed_s=row.get('elapsed_s'),ttft_ms=row.get('ttft_ms'),timings=row.get('timings'),
        stop_type=row.get('stop_type'),error=row.get('error'),sse_error=row.get('sse_error'))


def analyze(root,matrix):
    expected=read(matrix)
    if not isinstance(expected,list) or len({c['id'] for c in expected})!=len(expected):raise ValueError('Matrix must contain unique case IDs')
    cases=[]
    for cfg in expected:
        path=root/cfg.get('result_group','')/cfg['id']
        artifacts={name:dict(path=str((path/name).resolve()),sha256=digest(path/name),present=(path/name).is_file())
                   for name in ('case.json','summary.json','requests.jsonl','invocation.json','server.log','failure.json')}
        failure=read(path/'failure.json')
        case=dict(id=cfg['id'],expected=cfg,artifacts=artifacts,status='pending',failure=failure,_rows=[])
        if not(path/'summary.json').is_file():
            case['status']='failed' if failure else ('pending' if path.exists() else 'missing')
            cases.append(case);continue
        errors=[]
        actual=read(path/'case.json',{})
        summary=read(path/'summary.json',{})
        invocation=read(path/'invocation.json',{})
        try:
            rs=[json.loads(line) for line in (path/'requests.jsonl').read_text().splitlines() if line.strip()]
        except Exception as exc:rs=[];errors.append('request JSONL read/parse failure: '+str(exc))
        if any(not isinstance(r,dict) for r in rs):
            errors.append('request JSONL contains non-object rows');rs=[r for r in rs if isinstance(r,dict)]
        if not actual:errors.append('complete summary missing case.json')
        for key in ('id','variant','comparison_group'):
            if actual.get(key)!=cfg.get(key):errors.append('case.json disagrees with matrix: '+key)
        if actual.get('repeat',0)!=cfg.get('repeat',0):errors.append('case repeat disagrees with matrix')
        if not summary.get('ok'):errors.append('summary reports failure')
        if len(rs)!=cfg.get('requests',6):errors.append('request row count differs from matrix')
        indices=[r.get('index') for r in rs]
        if sorted(indices,key=str)!=sorted(range(cfg.get('requests',6)),key=str):errors.append('missing/duplicate/unexpected request indices')
        request_checks=[compact_row(r,cfg.get('output_tokens',0)) for r in rs]
        if any(r['validation_errors'] for r in request_checks):errors.append('one or more requests fail independent stream evidence validation')
        case.update(status='failed' if errors else 'complete',case=actual,summary=summary,
            validation_errors=errors,request_checks=request_checks,_rows=rs,
            binary_sha256=invocation.get('binary_sha256'),radiance_home=invocation.get('radiance_home'),
            experiment_env=invocation.get('experiment_env'),group_id=invocation.get('group_id'),
            metrics=aggregate(rs) if not errors else None)
        cases.append(case)
    groups={}
    for name in sorted({c['expected'].get('comparison_group','ungrouped') for c in cases}):
        cs=[c for c in cases if c['expected'].get('comparison_group','ungrouped')==name]
        complete=[c for c in cs if c['status']=='complete']
        variants={}
        for variant in sorted({c.get('case',c['expected']).get('variant','unknown') for c in cs}):
            eligible=[c for c in complete if c['case']['variant']==variant]
            rs=[r for c in eligible for r in c['_rows']]
            variants[variant]=dict(included_cases=[c['id'] for c in eligible],
                excluded_cases=[dict(id=c['id'],status=c['status']) for c in cs if c.get('case',c['expected']).get('variant')==variant and c['status']!='complete'],
                metrics=aggregate(rs),by_kind={k:aggregate([r for r in rs if r.get('kind')==k]) for k in sorted({r.get('kind','unknown') for r in rs})})
        pairs=[];unpaired=[]
        for c in cs:
            if c.get('case',c['expected']).get('variant')=='baseline' or c['status']!='complete':continue
            matches=[b for b in complete if b['case'].get('variant')=='baseline' and b['case'].get('repeat',0)==c['case'].get('repeat',0)]
            if len(matches)==1:pairs.append(compare(matches[0],c))
            else:unpaired.append(dict(case=c['id'],reason='no unique completed baseline with same group/repeat',baseline_candidates=[b['id'] for b in matches]))
        group_complete=all(c['status']=='complete' for c in cs) and not unpaired
        baseline=variants.get('baseline',{}).get('metrics',{})
        for variant,v in variants.items():
            v['changes_vs_baseline_percent']={k:(v['metrics'][k]/baseline[k]-1)*100 if baseline.get(k) and v['metrics'].get(k)is not None else None for k in ('weighted_generation_tps','weighted_request_total_tps','median_ttft_ms')}
        groups[name]=dict(expected_cases=[c['id'] for c in cs],complete=group_complete,
            variants=variants,pairs=pairs,unpaired_cases=unpaired)
    route=read(root/'route-audit.json')
    excluded=bool(route and (route.get('exclude_as_optimized_serving_evidence') or route.get('optimized_route_executed') is False))
    for g in groups.values():
        g['eligible_as_optimized_serving_evidence']=not excluded
        if excluded:
            for v in g['variants'].values():
                v['raw_observed_changes_vs_baseline_percent']=v['changes_vs_baseline_percent']
                v['changes_vs_baseline_percent']={k:None for k in v['changes_vs_baseline_percent']}
    for c in cases:c.pop('_rows',None)
    return dict(version=1,generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        route_audit=route,route_audit_sha256=digest(root/'route-audit.json'),eligible_as_optimized_serving_evidence=not excluded,
        root=str(root.resolve()),matrix=dict(path=str(matrix.resolve()),sha256=digest(matrix)),
        report_script=dict(path=str(Path(__file__).resolve()),sha256=digest(Path(__file__))),
        expected_cases=len(expected),complete_cases=sum(c['status']=='complete' for c in cases),
        pending_cases=[c['id'] for c in cases if c['status']=='pending'],missing_cases=[c['id'] for c in cases if c['status']=='missing'],
        failed_cases=[c['id'] for c in cases if c['status']=='failed'],groups=groups,cases=cases,
        notes=['Only cases listed in the supplied matrix are considered. A summary plus validated request evidence is required for inclusion in metrics.',
            'Failed cases are excluded whole, with explicit errors; no partial-success pooling.',
            'Pairing uses exact comparison_group and repeat keys and request index/kind. No reverse-order or repeat-count assumption.',
            'Full token arrays are read and compared in memory; analysis stores raw request-file SHA256, token-array hashes/counts and parity results, not duplicated full arrays.',
            'Generation TPS=sum(predicted_n-1)/sum(predicted_ms/1000); total request TPS=sum(token-array lengths)/sum(client elapsed seconds); TTFT is a median.',
            'Raw request files and matrix plus script hashes make the calculation reproducible; binary hashes come from saved invocation evidence.',
            'Native component measurements are outside this serving-only report. No result percentages are added across groups.'])


def markdown(data):
    ready=data['complete_cases']==data['expected_cases']
    lines=['# Ordered serving experiment','',
        f"{'Complete' if ready else 'Incomplete'}: {data['complete_cases']}/{data['expected_cases']} matrix cases validated; pending={len(data['pending_cases'])}, missing={len(data['missing_cases'])}, failed={len(data['failed_cases'])}. See [analysis.json](analysis.json) for artifact paths/hashes, individual request checks and exclusions.",'']
    if not data.get('eligible_as_optimized_serving_evidence',True):
        lines+=['**EXCLUDED as optimized serving evidence: optimized route did not execute.** Raw request metrics and parity below are preserved only as an audit; they do not measure the intended optimization.', '',str(data['route_audit'].get('reason','')), '', 'Replacement: '+str(data['route_audit'].get('replacement','pending')),'']
    num=lambda v:f'{v:.3f}' if isinstance(v,(int,float)) else '—'
    pct=lambda v:f'{v:+.2f}%' if isinstance(v,(int,float)) else '—'
    for name,g in data['groups'].items():
        lines += [f'Comparison group: `{name}`.','',
            '| Variant | Valid cases / excluded | Requests | Generation TPS | Total request TPS | Median TTFT ms | Generation / total change |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for variant,v in g['variants'].items():
            m=v['metrics'];delta=v['changes_vs_baseline_percent']
            change=f"{pct(delta['weighted_generation_tps'])} / {pct(delta['weighted_request_total_tps'])}" if g['complete'] else 'pending matrix completion'
            if not g.get('eligible_as_optimized_serving_evidence',True):change='excluded: inactive route'
            lines.append(f"| {variant} | {len(v['included_cases'])} / {len(v['excluded_cases'])} | {m['requests']} | {num(m['weighted_generation_tps'])} | {num(m['weighted_request_total_tps'])} | {num(m['median_ttft_ms'])} | {change} |")
        lines+=['']
        for pair in g['pairs']:
            lines.append(f"`{pair['reference']}` → `{pair['variant_case']}`: exact prompt/token pairs {pair['exact_prompt_token_pairs']}/{pair['paired_requests']}; matching proposed/accepted draft-count pairs {pair['matching_draft_count_pairs']}/{pair['paired_requests']}.")
        if g['unpaired_cases']:lines.append('Unpaired completed cases remain explicit in JSON; no unique same-repeat baseline was available.')
        lines+=['']
    lines+=['Metrics pool valid complete cases; failed cases are excluded whole and listed explicitly. Generation TPS excludes the first token under the server timing convention. Total TPS uses returned token IDs and client request elapsed time; it does not include model startup. Per-kind metrics and stop types are in JSON. No native component timing, repeat-order assumption, statistical significance or unmeasured workload gain is inferred.','',
        'Reproduce: `python3 experiments/deepinfer/ordered_report.py --root <result-directory> --matrix <exact-matrix.json>`. The supplied matrix, report script, raw request JSONL, per-case metadata and binary hashes are retained in analysis. Full arrays remain solely in the hashed raw request files.','']
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--matrix',type=Path,required=True)
    args=p.parse_args();data=analyze(args.root,args.matrix)
    args.root.mkdir(parents=True,exist_ok=True)
    (args.root/'analysis.json').write_text(json.dumps(data,indent=2)+'\n')
    (args.root/'README.md').write_text(markdown(data))
    print(json.dumps({k:data[k] for k in ('expected_cases','complete_cases','pending_cases','missing_cases','failed_cases')}))


if __name__=='__main__':main()
