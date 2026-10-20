#!/usr/bin/env python3
"""Offline matched-workload cumulative defaults comparison; no inference or service calls."""
import argparse
import collections
import importlib.util
import json
import re
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent


def load(name,file):
    spec=importlib.util.spec_from_file_location(name,HERE/file)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


base=load('cumulative_base','device_proposals_report.py')
bench=load('cumulative_validate','bench.py')


def classify(rows):
    first={};errors=[]
    for r in sorted(rows,key=lambda r:r.get('index',-1)):
        kind=r.get('kind','missing');sha=r.get('prompt_sha256')
        if kind not in first:
            first[kind]=sha;r['cache_subset']='cold';r['same_kind_prompt_match']=bool(sha)
        else:
            same=bool(sha) and sha==first[kind]
            cached=r.get('timings',{}).get('cache_n',0)>0
            r['same_kind_prompt_match']=same
            r['warm_cache_positive']=cached
            r['cache_subset']='warm' if same and cached and r.get('ok') else 'warm_unverified'
            if r['cache_subset']=='warm_unverified':
                errors.append(dict(index=r.get('index'),kind=kind,prompt_matches_first=same,cache_n=r.get('timings',{}).get('cache_n'),ok=r.get('ok')))
    return errors


def metrics(rows):
    good=[r for r in rows if r.get('ok')]
    total=sum(r['timings']['predicted_n'] for r in good)
    gen_tokens=sum(max(0,r['timings']['predicted_n']-1) for r in good)
    elapsed=sum(r.get('elapsed_s',0) for r in good)
    gen_s=sum(r['timings']['predicted_ms']/1000 for r in good)
    ttft=[r['ttft_ms'] for r in good if r.get('ttft_ms') is not None]
    proposed=sum(r['timings'].get('draft_n',0) for r in good)
    accepted=sum(r['timings'].get('draft_n_accepted',0) for r in good)
    return dict(requests=len(rows),successful_requests=len(good),output_tokens=total,
        elapsed_s=elapsed,generation_s=gen_s,generation_tokens_excluding_first=gen_tokens,
        weighted_request_total_tps=total/elapsed if elapsed else None,
        weighted_generation_tps=gen_tokens/gen_s if gen_s else None,
        median_ttft_ms=statistics.median(ttft) if ttft else None,
        prompt_tokens=sum(r['timings']['prompt_n'] for r in good),
        cached_tokens=sum(r['timings'].get('cache_n',0) for r in good),
        draft_tokens=proposed,accepted_draft_tokens=accepted,draft_acceptance=accepted/proposed if proposed else None,
        stop_types=dict(collections.Counter(r.get('stop_type') for r in good)))


def subsets(rows):
    selected={'all':rows,'cold':[r for r in rows if r['cache_subset']=='cold'],
        'warm':[r for r in rows if r['cache_subset']=='warm'],
        'warm_expected':[r for r in rows if r['cache_subset']!='cold'],
        'warm_unverified':[r for r in rows if r['cache_subset']=='warm_unverified']}
    return {key:metrics(value) for key,value in selected.items()}


def snapshot_audit(log):
    marker='prefix cache: reset'
    seen=marker in log
    scope=log.rsplit(marker,1)[-1] if seen else ''
    captures=[dict(position=int(p),bytes=int(b),slot=int(s)) for p,b,s in re.findall(r'draft[- ]snapshot: captured position=(\d+) bytes=(\d+) slot=(\d+)',scope)]
    restores=[dict(position=int(p),blocks=int(b),slot=int(s)) for p,b,s in re.findall(r'draft[- ]snapshot: restored position=(\d+) blocks=(\d+) slot=(\d+)',scope)]
    return dict(prefix_reset_marker_present=seen,scope='After last prefix reset, excluding warmups' if seen else 'Unavailable: no reset marker; no warmup-contaminated counts inferred',
        captures=captures,restores=restores,capture_count=len(captures) if seen else None,
        restore_count=len(restores) if seen else None,
        capture_payload_bytes=sum(r['bytes'] for r in captures) if seen else None,
        largest_single_capture_bytes=max((r['bytes'] for r in captures),default=None),
        restored_blocks=sum(r['blocks'] for r in restores) if seen else None,
        live_snapshot_storage_bytes=None,restore_payload_bytes=None,
        limitation='Capture payload sum is repeated copy payload, not simultaneous snapshot VRAM. Restore logs expose blocks but no byte count. No request-ID mapping or Debug-only proposal counts are assumed.')


def pairs(cases,reference,variant):
    result=[]
    for c in cases:
        if c['config']['variant']!=variant:continue
        ref=next((r for r in cases if r['config']['variant']==reference and r['config']['repeat']==c['config']['repeat']),None)
        if ref is None:continue
        p=base.compare(ref,c)
        p['reference_variant']=reference;p['variant']=variant;p['repeat']=c['config']['repeat']
        p['variant_case']=p.pop('device');p['reference_case']=p.pop('baseline')
        left={(r.get('index'),r.get('kind')):r for r in ref['requests']}
        right={(r.get('index'),r.get('kind')):r for r in c['requests']}
        for row in p['requests']:
            key=(row['index'],row['kind']);a=left.get(key,{});b=right.get(key,{})
            row['reference_subset']=a.get('cache_subset');row['variant_subset']=b.get('cache_subset')
            row['reference_cache_n']=a.get('timings',{}).get('cache_n');row['variant_cache_n']=b.get('timings',{}).get('cache_n')
            row['reference_draft_n']=a.get('timings',{}).get('draft_n');row['variant_draft_n']=b.get('timings',{}).get('draft_n')
            row['reference_draft_accepted']=a.get('timings',{}).get('draft_n_accepted');row['variant_draft_accepted']=b.get('timings',{}).get('draft_n_accepted')
        result.append(p)
    return result


def changes(a,b):
    result={}
    for subset in ('all','cold','warm'):
        result[subset]={}
        for metric in ('weighted_request_total_tps','weighted_generation_tps','median_ttft_ms'):
            x,y=a[subset][metric],b[subset][metric]
            result[subset][metric]=(y/x-1)*100 if x and y is not None else None
    return result


def markdown(data):
    complete=data['complete_and_valid']
    lines=['# Cumulative defaults on two repeated inputs','',
        'Complete matched-workload measurements.' if complete else 'INCOMPLETE OR INVALID: final cumulative gain claims are pending.',
        f"Cases: {data['completed_cases']}/{data['expected_cases']}; failures: {len(data['failed_cases'])}; warm cache/provenance violations: {len(data['warm_validation_errors'])}; parity failures: {len(data.get('parity_failures',[]))}. See [measurements.json](measurements.json).",'',
        'C1/TP1, 11264 MiB reserve, 114656 context capacity. Two fixed approximately 8K code/prose inputs alternate serially, with six 128-token requests per case, temperature 0.6, seed 42, top-k 40 and top-p 0.9. These are repeated fixed inputs, not appended assistant conversation histories. Global order is original, current, wide, wide, current, original.','',
        '| Variant / subset | Requests | Total request TPS | Generation TPS | Median TTFT ms | Cached tokens |',
        '|---|---:|---:|---:|---:|---:|']
    def num(v):return f'{v:.3f}' if isinstance(v,(int,float)) else '—'
    for variant in ('original','current','wide'):
        for subset in ('all','cold','warm'):
            a=data['variants'].get(variant,{}).get('subsets',{}).get(subset)
            if a:lines.append(f"| {variant} / {subset} | {a['successful_requests']}/{a['requests']} | {num(a['weighted_request_total_tps'])} | {num(a['weighted_generation_tps'])} | {num(a['median_ttft_ms'])} | {a['cached_tokens']} |")
    lines+=['','Cold means the first measured request of each kind in each case, regardless of any shared incidental cached prefix. Warm requires a later same-kind request with the identical prompt SHA and cache_n>0. Unverified warm candidates stay explicit in JSON and invalidate a completed gain claim. Generation TPS pools predicted_n−1 / predicted_ms; total request TPS pools output tokens / client elapsed seconds. TTFT is reported separately.','',
        '| Direct same-workload comparison / subset | Total TPS change | Generation TPS change | TTFT change | Exact prompt/token pairs |',
        '|---|---:|---:|---:|---:|']
    for name,c in data['comparisons'].items():
        for subset in ('all','cold','warm'):
            ms=c['changes_percent'][subset]
            checks=[r for p in c['pairs'] for r in p['requests'] if subset=='all' or (r.get('reference_subset')==subset and r.get('variant_subset')==subset)]
            match=f"{sum(r.get('exact_tokens',False) for r in checks)}/{len(checks)}"
            vals=[f"{ms[k]:+.2f}%" if complete and ms[k] is not None else 'pending' for k in ('weighted_request_total_tps','weighted_generation_tps','median_ttft_ms')]
            lines.append(f"| {name} / {subset} | {' | '.join(vals)} | {match} |")
    lines+=['','Each comparison is measured directly on the same workload; percentages are never added across experiments or across cold/warm subsets. Wide means current defaults plus experimental MXFP4 folding; original is the frozen original binary, current is the promoted default configuration. Per-kind metrics, full token arrays, prompt hashes, binary hashes, raw counters and snapshot events remain in JSON.','',
        '| Variant | Capture events | Restore events | Summed capture payload bytes | Largest single capture bytes |',
        '|---|---:|---:|---:|---:|']
    for v,info in data['variants'].items():
        audits=info['snapshot_audits'];known=all(a['prefix_reset_marker_present'] for a in audits)
        lines.append(f"| {v} | {sum(a['capture_count'] or 0 for a in audits) if known else 'unknown'} | {sum(a['restore_count'] or 0 for a in audits) if known else 'unknown'} | {sum(a['capture_payload_bytes'] or 0 for a in audits) if known else 'unknown'} | {max((a['largest_single_capture_bytes'] or 0 for a in audits),default=0) if known else 'unknown'} |")
    lines+=['','Snapshot log counts are taken only after each case’s last prefix reset. Capture bytes are repeated copy payload, not simultaneous retained VRAM; restore bytes and live snapshot storage are unavailable from these logs. Default per-step proposal logs are Debug-only, so their absence here cannot establish route inactivity. Serialized two-input cache reuse demonstrates this workload only: no eight-stream capacity, full replay loop, head/state optimization or unmeasured remaining opportunity is claimed. Two repeats are exploratory; latency/generation gains are not statistical confidence estimates.','']
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'results/cumulative-defaults')
    p.add_argument('--matrix',type=Path,default=HERE/'cumulative-matrix.json')
    args=p.parse_args();expected=json.loads(args.matrix.read_text())
    cases=[];missing=[];warm_errors=[]
    for cfg in expected:
        path=args.root/cfg.get('result_group','')/cfg['id'];summary=base.read(path/'summary.json')
        if summary is None:missing.append(dict(id=cfg['id'],path=str(path),failure=base.read(path/'failure.json')));continue
        rs=base.rows(path/'requests.jsonl');errors=[]
        if len(rs)!=cfg['requests'] or len({r.get('index') for r in rs})!=len(rs):errors.append('missing or duplicate request rows')
        for r in rs:
            if r.get('ok'):
                try:bench.validate_completion_final(dict(stop_type=r.get('stop_type'),timings=r.get('timings')),r.get('tokens',[]),dict(n_predict=cfg['output_tokens']))
                except Exception as exc:r['reported_ok']=True;r['ok']=False;r['evidence_error']=str(exc)
            if not r.get('ok'):errors.append(dict(index=r.get('index'),error=r.get('error') or r.get('evidence_error')))
            elif len(r.get('tokens',[]))!=cfg['output_tokens']:
                errors.append(dict(index=r.get('index'),error='fixed-output benchmark did not return its requested token count'))
        we=classify(rs);warm_errors.extend(dict(case=cfg['id'],**e) for e in we)
        inv=base.read(path/'invocation.json',{});log=(path/'server.log').read_text(errors='replace') if (path/'server.log').exists() else ''
        case=dict(id=cfg['id'],config=cfg,path=str(path),summary=summary,requests=rs,validation_errors=errors,warm_validation_errors=we,
            binary_sha256=inv.get('binary_sha256'),radiance_home=inv.get('radiance_home'),group_id=inv.get('group_id'),
            subsets=subsets(rs),snapshot=snapshot_audit(log),stats_before=base.read(path/'stats-before.json',{}),stats_after=base.read(path/'stats-after.json',{}),
            measured_stats_delta=summary.get('stats_delta',{}),sampled_peak_card_vram_bytes=summary.get('sampled_peak_card_vram_bytes'),
            error_lines=[s for s in log.splitlines() if any(t in s for t in ('acceptance disagrees','identity/shape mismatch','ERROR','queue faulted'))])
        cases.append(case)
    variants={}
    for variant in ('original','current','wide'):
        cs=[c for c in cases if c['config']['variant']==variant];rs=[r for c in cs for r in c['requests']]
        variants[variant]=dict(case_ids=[c['id'] for c in cs],subsets=subsets(rs),
            by_kind={k:subsets([r for r in rs if r.get('kind')==k]) for k in sorted({r.get('kind','missing') for r in rs})},
            snapshot_audits=[c['snapshot'] for c in cs],binary_sha256=sorted({c['binary_sha256'] for c in cs if c['binary_sha256']}))
    comparisons={}
    for reference,variant in (('original','current'),('original','wide'),('current','wide')):
        comparisons[f'{reference}→{variant}']=dict(reference=reference,variant=variant,pairs=pairs(cases,reference,variant),
            changes_percent=changes(variants[reference]['subsets'],variants[variant]['subsets']),
            changes_by_kind={k:changes(variants[reference]['by_kind'][k],variants[variant]['by_kind'][k]) for k in set(variants[reference]['by_kind'])&set(variants[variant]['by_kind'])})
    failed=[c['id'] for c in cases if not c['summary'].get('ok') or c['validation_errors'] or c['error_lines']]
    parity_failures=[dict(comparison=name,reference_case=p['reference_case'],variant_case=p['variant_case'])
                     for name,c in comparisons.items() for p in c['pairs'] if not p['exact_all']]
    result=dict(version=1,expected_cases=len(expected),completed_cases=len(cases),missing_cases=missing,failed_cases=failed,
        warm_validation_errors=warm_errors,parity_failures=parity_failures,
        complete_and_valid=len(cases)==len(expected) and not missing and not failed and not warm_errors and not parity_failures,
        variants=variants,comparisons=comparisons,cases=cases,
        scope='Six global ABCCBA cases; two fixed alternating repeated inputs serialized C1, not appended assistant histories; matched workload cumulative changes only.')
    args.root.mkdir(parents=True,exist_ok=True)
    (args.root/'measurements.json').write_text(json.dumps(result,indent=2)+'\n')
    (args.root/'README.md').write_text(markdown(result))
    print(json.dumps(dict(root=str(args.root),completed=len(cases),expected=len(expected),failed=failed,warm_errors=len(warm_errors),complete_and_valid=result['complete_and_valid'])))


if __name__=='__main__':main()
