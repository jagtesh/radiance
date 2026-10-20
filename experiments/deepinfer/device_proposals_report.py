#!/usr/bin/env python3
"""Offline evidence report for constrained BLOCK proposal experiments."""
import argparse
import collections
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def aggregate(cases):
    rs = [r for c in cases for r in c['requests'] if r.get('ok')]
    outputs = sum(r.get('timings', {}).get('predicted_n', len(r.get('tokens', []))) for r in rs)
    generation_tokens = sum(max(0, r.get('timings', {}).get('predicted_n', len(r.get('tokens', []))) - 1) for r in rs)
    generation_s = sum(r.get('timings', {}).get('predicted_ms', 0) / 1000 for r in rs)
    elapsed = sum(r.get('elapsed_s', 0) for r in rs)
    wall = sum(c['summary'].get('wall_s', 0) for c in cases)
    return dict(cases=len(cases), successful_requests=len(rs), output_tokens=outputs,
                generation_tokens_excluding_first=generation_tokens, generation_s=generation_s,
                request_elapsed_s=elapsed, case_wall_s=wall,
                weighted_generation_tps=generation_tokens / generation_s if generation_s else None,
                weighted_request_total_tps=outputs / elapsed if elapsed else None,
                weighted_case_wall_tps=outputs / wall if wall else None,
                stop_types=dict(collections.Counter(r.get('stop_type', 'missing') for r in rs)),
                output_lengths=[len(r.get('tokens', [])) for r in rs],
                requested_budgets=[r.get('requested_output_tokens') for r in rs])


def compare(a, b):
    left = {(r.get('index'), r.get('kind')): r for r in a['requests']}
    right = {(r.get('index'), r.get('kind')): r for r in b['requests']}
    checks = []
    for key in sorted(set(left) | set(right), key=str):
        x, y = left.get(key), right.get(key)
        check = dict(index=key[0], kind=key[1], both_present=x is not None and y is not None)
        if x is not None and y is not None:
            good = x.get('ok', False) and y.get('ok', False)
            same_prompt = bool(x.get('prompt_sha256')) and x.get('prompt_sha256') == y.get('prompt_sha256')
            xt, yt = x.get('tokens', []), y.get('tokens', [])
            mismatch = next((i for i, (u, v) in enumerate(zip(xt, yt)) if u != v), None)
            if mismatch is None and len(xt) != len(yt): mismatch = min(len(xt), len(yt))
            check.update(successful=good, prompt_match=same_prompt,
                         exact_tokens=good and same_prompt and xt == yt,
                         baseline_tokens=len(xt), device_tokens=len(yt), first_token_mismatch=mismatch,
                         baseline_stop=x.get('stop_type'), device_stop=y.get('stop_type'),
                         stop_match=x.get('stop_type') == y.get('stop_type'),
                         requested_budget=x.get('requested_output_tokens'))
        checks.append(check)
    return dict(baseline=a['id'], device=b['id'], requests=checks,
                exact_all=bool(checks) and all(r.get('exact_tokens', False) for r in checks))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=HERE / 'results/device-proposals')
    p.add_argument('--matrix', type=Path, default=HERE / 'device-proposals-matrix.json')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    destination = args.out or args.root / 'measurements.json'
    expected = read(args.matrix, [])
    cases, missing, failures = [], [], []
    trace_spec = importlib.util.spec_from_file_location('completion_summary', HERE / 'summarize-completion-trace.py')
    trace_mod = importlib.util.module_from_spec(trace_spec); trace_spec.loader.exec_module(trace_mod)
    for cfg in expected:
        path = args.root / cfg.get('result_group', '') / cfg['id']
        summary = read(path / 'summary.json')
        if summary is None:
            missing.append(dict(id=cfg['id'], path=str(path), invocation_present=(path / 'invocation.json').exists()))
            continue
        inv = read(path / 'invocation.json', {})
        log = (path / 'server.log').read_text(errors='replace') if (path / 'server.log').exists() else ''
        closed = [dict(re.findall(r'(\w+)=(-?\d+)', line)) for line in log.splitlines() if 'EXPERIMENT block_device collect ' in line]
        drains = [line for line in log.splitlines() if 'EXPERIMENT block_device drain ' in line]
        case = dict(id=cfg['id'], config=cfg, path=str(path), summary=summary,
                    requests=rows(path / 'requests.jsonl'), binary_sha256=inv.get('binary_sha256'),
                    headroom_mib=cfg.get('headroom_mib'), max_context=cfg.get('max_context'),
                    proposal_audit=dict(collect_count=len(closed), drain_count=len(drains),
                        accepted_sum=sum(int(r.get('acc', 0)) for r in closed),
                        verify_depths=dict(collections.Counter(r.get('depth') for r in closed)),
                        proposal_waits_values=sorted(set(r.get('proposal_waits') for r in closed), key=str),
                        all_logged_collects_no_proposal_wait=all(r.get('proposal_waits') == '0' for r in closed) if closed else None,
                        drain_lines=drains,
                        limitation='Collect/drain lines count closed asynchronous holds; no enqueue counter exists. Absence does not prove eligibility or speedup.'),
                    error_lines=[line for line in log.splitlines() if any(s in line for s in ('identity/shape mismatch','acceptance disagrees','ERROR','queue faulted'))])
        trace_path = path / 'completion-trace.json'
        if trace_path.exists():
            case['trace'] = trace_mod.summarize(read(trace_path))
            case['trace_path'] = str(trace_path)
        if not summary.get('ok') or any(not r.get('ok') for r in case['requests']) or case['error_lines']:
            failures.append(case['id'])
        cases.append(case)
    grouped = collections.defaultdict(list)
    for c in cases: grouped[c['config']['comparison_group']].append(c)
    groups = {}
    for name, cs in grouped.items():
        variants = {v: aggregate([c for c in cs if c['config']['variant'] == v]) for v in ('baseline','device')}
        pairs = []
        for repeat in sorted({c['config'].get('repeat', 0) for c in cs}):
            matching = {c['config']['variant']: c for c in cs if c['config'].get('repeat', 0) == repeat}
            if 'baseline' in matching and 'device' in matching: pairs.append(compare(matching['baseline'], matching['device']))
        gains = {}
        for metric in ('weighted_generation_tps','weighted_request_total_tps','weighted_case_wall_tps'):
            a, b = variants['baseline'][metric], variants['device'][metric]
            gains[metric] = (b / a - 1) * 100 if a and b else None
        by_kind = {}
        for kind in sorted({r.get('kind', 'missing') for c in cs for r in c['requests']}):
            by_kind[kind] = {v: aggregate([dict(c, requests=[r for r in c['requests'] if r.get('kind') == kind]) for c in cs if c['config']['variant'] == v]) for v in ('baseline','device')}
            # A mixed case wall cannot be allocated to an individual kind.
            for value in by_kind[kind].values(): value['weighted_case_wall_tps'] = value['case_wall_s'] = None
        groups[name] = dict(variants=variants, gains_percent=gains, by_kind=by_kind, pairs=pairs)
    result = dict(version=1, expected_cases=len(expected), completed_cases=len(cases), missing_cases=missing,
                  failed_cases=failures, groups=groups, cases=cases,
                  notes=['C1 hosted stream, TP1, 11264 MiB reserve, context capacity114656.',
                         'Generation TPS pools predicted_n-1 over predicted_ms; first token is excluded by server timing convention.',
                         'Request total TPS pools output tokens over client elapsed time. Case-wall TPS includes between-request runner overhead.',
                         'No arithmetic mean of per-request TPS is used.',
                         'Trace diagnostics are separate groups and must not establish an unprofiled speedup.',
                         'Query compute charge shifts into the following target collect with asynchronous transport; compare end-to-end metrics.',
                         'Missing cases remain explicit; no completed suite claim follows from a partial report.'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(output=str(destination), completed=len(cases), expected=len(expected), failures=failures, missing=len(missing))))


if __name__ == '__main__': main()
