#!/usr/bin/env python3
"""Summarize diagnostic DFlash2 stage lines from captured server logs as JSON."""
import argparse
import json
import re
import statistics
from pathlib import Path


def summarize(lines):
    rows = []
    superseded_v1_steps = 0
    for line in lines:
        if "EXPERIMENT dflash_stage " not in line:
            continue
        values = dict(re.findall(r"([a-z_]+)=(-?[0-9]+(?:\.[0-9]+)?)", line))
        required = ("context_ms", "query_ms", "readback_ms", "total_ms", "context_rows", "query_rows")
        if not all(name in values for name in required):
            continue
        # V1 did not drain outstanding target prefill before timing the context pass. Its
        # context attribution is invalid; retain original logs but exclude their timings.
        if values.get("profile_version") != "2":
            superseded_v1_steps += 1
            continue
        if not all(name in values for name in ("upstream_wait_ms", "driver_excluding_upstream_ms")):
            continue
        rows.append({name: float(value) for name, value in values.items()})
    inline_steps = sum(row.get("context_in_target", 0) != 0 for row in rows)
    result = {"profile_version": 2, "steps": len(rows), "diagnostic_fences": True,
              "target_integrated_context_steps": inline_steps,
              "separate_context_timing_complete": inline_steps == 0,
              "superseded_v1_steps": superseded_v1_steps,
              "warning": "Stage fences perturb execution; use separate unprofiled runs for throughput. "
                         "V1 lines without profile_version=2 are excluded: context_ms could include "
                         "queued target prefill, making stage attribution invalid. "
                         "When context_in_target=1, context GPU work is part of target collection/"
                         "upstream timing; context_ms=0 does not mean that work was eliminated."}
    for label, selected in (("all", rows), ("query_steps", [r for r in rows if r["query_rows"] > 0]),
                            ("context_only_steps", [r for r in rows if r["query_rows"] == 0])):
        result[label] = {"steps": len(selected)}
        for name in ("context_ms", "query_ms", "readback_ms", "upstream_wait_ms", "total_ms",
                     "driver_excluding_upstream_ms"):
            ordered = sorted(r[name] for r in selected)
            if ordered:
                result[label][name] = {"sum": sum(ordered), "mean": statistics.mean(ordered),
                                       "median": statistics.median(ordered),
                                       "p95": ordered[max(0, (95 * len(ordered) + 99) // 100 - 1)]}
        for name in ("context_rows", "query_rows"):
            result[label][name] = int(sum(r[name] for r in selected))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.log.read_text(errors="replace").splitlines()), indent=2))
