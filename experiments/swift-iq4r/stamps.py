#!/usr/bin/env python3
"""stamps.py CSV -- a served step's time from RADIANCE_AQL_STAMP records: for each recorded pass
(by its record count), launches, the span from the first launch's start to the last one's end,
the kernels' own time on the main queue, and the time no kernel of that queue was running."""
import csv, sys, collections
rows = list(csv.DictReader(open(sys.argv[1])))
by = collections.defaultdict(list)
for r in rows: by[(r['records'], r['play'])].append(r)
agg = collections.defaultdict(list)
for (rec, play), rs in by.items():
    q = collections.Counter(r['queue'] for r in rs).most_common(1)[0][0]
    main = sorted([(int(r['start_ns']), int(r['end_ns'])) for r in rs if r['queue'] == q])
    span = max(e for _, e in main) - main[0][0]
    busy = 0; cur_s, cur_e = main[0]
    for s, e in main[1:]:
        if s > cur_e: busy += cur_e - cur_s; cur_s, cur_e = s, e
        else: cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    agg[rec].append((len(rs), len(main), span / 1e6, busy / 1e6, (span - busy) / 1e6,
                     sum(e - s for s, e in main) / 1e6))
for rec, v in sorted(agg.items(), key=lambda x: -int(x[0])):
    n = len(v); m = lambda i: sum(x[i] for x in v) / n
    print(f'pass of {rec} records: {n} plays; {m(0):.0f} launches ({m(1):.0f} on the main queue); '
          f'span {m(2):.2f} ms, a kernel running {m(3):.2f} ms, idle between {m(4):.2f} ms; '
          f'sum of kernel times {m(5):.2f} ms')
