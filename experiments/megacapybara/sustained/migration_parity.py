#!/usr/bin/env python3
"""Check token identity for a migration of the SAME speculative algorithm.

This is a regression check, not the sampled-law criterion for different algorithms.
Inputs are measurement directories from the compiled sustained runner.
"""
import argparse
import json
from pathlib import Path


def compare(reference, candidate):
    rows = []
    for path in sorted(reference.glob('*.json')):
        old = json.loads(path.read_text())
        if not isinstance(old, dict) or 'tokens' not in old or 'sampling' not in old:
            continue
        other = candidate / path.name
        row = {'id': old['id'], 'sampling': old['sampling']}
        if not other.exists():
            row['status'] = 'pending'
        else:
            new = json.loads(other.read_text())
            same_inputs = all(old.get(k) == new.get(k) for k in ('prompt_sha256', 'request'))
            identical = old['tokens'] == new['tokens']
            complete = old['ok'] and new['ok'] and not old['early_stop'] and not new['early_stop']
            row.update(status='passed' if same_inputs and identical and complete else 'failed',
                       inputs_identical=same_inputs, tokens_identical=identical,
                       reference_tokens=len(old['tokens']), candidate_tokens=len(new['tokens']),
                       reference_tps=old['generation_tps'], candidate_tps=new['generation_tps'])
            if not identical:
                row['first_mismatch'] = next((i for i, (a, b) in enumerate(zip(old['tokens'], new['tokens']))
                                              if a != b), min(len(old['tokens']), len(new['tokens'])))
        rows.append(row)
    return {'scope': 'Same-algorithm migration regression, including sampled fixed-seed identity; not a distribution proof',
            'reference': str(reference), 'candidate': str(candidate),
            'passed': bool(rows) and all(r['status'] == 'passed' for r in rows),
            'counts': {s: sum(r['status'] == s for r in rows) for s in ('passed', 'failed', 'pending')},
            'samples': rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    report = compare(a.reference, a.candidate)
    a.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['counts']))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
