#!/usr/bin/env python3
"""Summarise loadbench JSON lines: median GiB/s and seconds per (file, mode, threads)."""
import json
import os
import statistics
import sys
from collections import defaultdict


def main() -> int:
    rows = []
    for path in sys.argv[1:]:
        with open(path) as f:
            rows += [json.loads(line) for line in f if line.startswith("{")]
    if not rows:
        print("no results", file=sys.stderr)
        return 1

    groups = defaultdict(list)
    for r in rows:
        groups[(r["file"], r["mode"], r["threads"])].append(r)

    bad = [r for r in rows if r["verify"] == "MISMATCH"]
    warm = [r for r in rows if r["mode"].startswith("disk-") and r["resident"] > 0.01]
    for file in dict.fromkeys(r["file"] for r in rows):
        first = next(r for r in rows if r["file"] == file)
        print(f"\n### {os.path.basename(file)} ({first['gib']:.2f} GiB)\n")
        print("| mode | threads | dest | runs | median s | median GiB/s | min-max GiB/s |")
        print("|---|---|---|---|---|---|---|")
        for (f, mode, threads), rs in groups.items():
            if f != file:
                continue
            rate = [r["gib_s"] for r in rs]
            secs = [r["secs"] for r in rs]
            dest = "/".join(sorted({r["dev"] for r in rs}))
            print(f"| {mode} | {threads} | {dest} | {len(rs)} | {statistics.median(secs):.2f} | "
                  f"{statistics.median(rate):.2f} | {min(rate):.2f}-{max(rate):.2f} |")
    if warm:
        print(f"\n{len(warm)} disk run(s) started with the file in the page cache: not disk reads",
              file=sys.stderr)
    if bad:
        print(f"\n{len(bad)} run(s) failed readback verification", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
