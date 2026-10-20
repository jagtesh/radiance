#!/usr/bin/env python3
"""Summarize bounded native completion records; never treats unobserved time as GPU idle."""
import argparse
import collections
import json
from pathlib import Path


def summarize(data):
    rows = data.get("dispatches", [])
    identities = [(r["queue"], r["packet"]) for r in rows]
    proof = {
        "record_count_matches": len(rows) == data.get("recorded") == data.get("seen"),
        "unique_packets": len(set(identities)) == len(identities),
        "all_timestamps_complete": all(r.get("complete") and r.get("timestamp_valid") for r in rows),
        "no_data_loss": all(data.get(k) == 0 for k in ("dropped", "pending", "timestamp_failures", "initialization_failures")),
        "fresh_covered": data.get("fresh", 0) > 0,
        "replay_covered": data.get("replay", 0) > 0,
        "existing_completions_preserved": data.get("existing_completion_preserved", 0) > 0,
    }
    freq = data.get("gpu_ticks_per_second", 0)
    groups = collections.defaultdict(lambda: {"dispatches": 0, "summed_kernel_ms": 0.0})
    intervals = []
    for r in rows:
        g = groups[f'{r["step"]}:{r["phase"]}']
        g["dispatches"] += 1
        if r.get("timestamp_valid") and freq:
            g["summed_kernel_ms"] += (r["end_tick"] - r["start_tick"]) * 1000 / freq
            intervals.append((r["start_tick"], r["end_tick"]))
    intervals.sort()
    def union_ticks(values):
        total = 0
        lo = hi = None
        for a, b in sorted(values):
            if lo is None:
                lo, hi = a, b
            elif a <= hi:
                hi = max(hi, b)
            else:
                total += hi - lo
                lo, hi = a, b
        return total + (hi - lo if lo is not None else 0)

    phase_intervals = collections.defaultdict(list)
    step_intervals = collections.defaultdict(list)
    for r in rows:
        if r.get('timestamp_valid'):
            phase_intervals[r['phase']].append((r['start_tick'], r['end_tick']))
            step_intervals[(r['step'], r['phase'])].append((r['start_tick'], r['end_tick']))
    phase_totals = {phase: dict(dispatches=len(values),
        summed_kernel_ms=sum(b-a for a,b in values)*1000/freq if freq else None,
        interval_union_ms=union_ticks(values)*1000/freq if freq else None)
        for phase,values in phase_intervals.items()}
    for (step,phase), values in step_intervals.items():
        groups[f'{step}:{phase}']['interval_union_ms'] = union_ticks(values)*1000/freq if freq else None
    boundaries = []
    targets = sorted((step,min(a for a,_ in values)) for (step,phase),values in step_intervals.items() if phase=='target')
    for (step,phase), values in sorted(step_intervals.items()):
        if phase != 'query': continue
        end_query = max(b for _,b in values)
        following = next(((s,t) for s,t in targets if s>step), None)
        record = dict(query_step=step, query_end_tick=end_query, next_target_present=following is not None)
        if following:
            next_step,start_target = following
            record.update(target_step=next_step,target_start_tick=start_target,
                query_end_to_target_start_ms=(start_target-end_query)*1000/freq if freq else None,
                intervening_observed_dispatches=sum(r.get('timestamp_valid',False) and r['end_tick']>end_query and r['start_tick']<start_target for r in rows))
        boundaries.append(record)
    union = 0
    start = end = None
    for a, b in intervals:
        if start is None:
            start, end = a, b
        elif a <= end:
            end = max(end, b)
        else:
            union += end - start
            start, end = a, b
    if start is not None:
        union += end - start
    span = max((b for _, b in intervals), default=0) - min((a for a, _ in intervals), default=0)
    return {
        "source_valid": data.get("valid", False),
        "coverage_proof": proof,
        "fixture_coverage_valid": bool(data.get("valid")) and all(proof.values()),
        "groups": dict(groups),
        "phase_totals": phase_totals,
        "query_to_next_target_boundaries": boundaries,
        "observed_dispatch_union_ms": union * 1000 / freq if freq else None,
        "observed_dispatch_span_ms": span * 1000 / freq if freq else None,
        "unobserved_within_span_ms": (span - union) * 1000 / freq if freq else None,
        "limitations": ["Completion signals and timestamp harvesting perturb submission and execution.",
                        "Selected native kernel dispatches only; barriers and out-of-scope work are excluded.",
                        "Unobserved intervals can contain barriers, scheduling, copies on other queues, or work outside the selected scope; they are not proof of physical GPU idle.",
                        "Summed kernel times can overlap across queues. Host monotonic ns and GPU ticks have different origins.",
                        "Trace OFF runs determine end-to-end speedups."],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = summarize(json.loads(args.trace.read_text()))
    encoded = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
