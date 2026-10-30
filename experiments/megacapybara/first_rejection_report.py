#!/usr/bin/env python3
"""Summarize synthetic-fixture DFlash2 diagnostic stderr; no model or GPU access."""
import argparse
from collections import Counter, defaultdict
import json
import sys

MATCH = 'dflash_first_rejection'
UNMATCH = 'dflash_first_rejection_unmatched'
MATCH_FIELDS = {'step', 'generation', 'seq', 'offset', 'n_spec', 'draft', 'target',
                'coarse', 'retained', 'category'}
UNMATCH_FIELDS = {'step', 'seq', 'offset'}
CATEGORIES = {(0, 0): 'coarse_miss', (1, 0): 'truncated', (1, 1): 'selector_miss'}


def parse_record(line):
    words = line.split()
    markers = [i for i, word in enumerate(words) if word in (MATCH, UNMATCH)]
    if not markers:
        return None
    if len(markers) != 1:
        raise ValueError('multiple diagnostic markers')
    marker = words[markers[0]]
    fields = {}
    for word in words[markers[0] + 1:]:
        if word.count('=') != 1:
            raise ValueError('malformed field')
        key, value = word.split('=', 1)
        if not key or not value or key in fields:
            raise ValueError('empty or duplicate field')
        fields[key] = value
    expected = MATCH_FIELDS if marker == MATCH else UNMATCH_FIELDS
    if set(fields) != expected:
        raise ValueError('missing or unexpected fields')
    try:
        data = {key: value if key == 'category' else int(value) for key, value in fields.items()}
    except ValueError as exc:
        raise ValueError('non-integer field') from exc
    if data['step'] < 0 or data['seq'] < 0 or data['offset'] < 0:
        raise ValueError('negative identity or offset')
    if marker == MATCH:
        if (data['generation'] < 0 or data['n_spec'] <= 0 or
                data['offset'] >= data['n_spec'] or data['draft'] < 0 or
                data['target'] < 0 or data['draft'] == data['target']):
            raise ValueError('invalid generation, proposal, target, or offset')
        pair = (data['coarse'], data['retained'])
        if pair not in CATEGORIES or data['category'] != CATEGORIES[pair]:
            raise ValueError('impossible membership or contradictory category')
    data['matched'] = marker == MATCH
    return data


def report(lines):
    groups = defaultdict(list)
    errors = []
    for number, line in enumerate(lines, 1):
        try:
            record = parse_record(line)
        except ValueError as exc:
            errors.append({'line': number, 'error': str(exc)})
            continue
        if record is not None:
            groups[(record['step'], record['seq'])].append((number, record))
    records = []
    for (step, seq), group in sorted(groups.items()):
        if len(group) != 1:
            errors.append({'lines': [line for line, _ in group], 'error': 'duplicate step and seq',
                           'step': step, 'seq': seq})
        else:
            records.append(group[0][1])
    matched = [r for r in records if r['matched']]
    unmatched = [r for r in records if not r['matched']]
    category_counts = Counter(r['category'] for r in matched)
    offset_counts = defaultdict(Counter)
    for record in matched:
        offset_counts[str(record['offset'])][record['category']] += 1
    total = len(matched) + len(unmatched)
    return {
        'valid': not errors,
        'capture_coverage': {'matched': len(matched), 'unmatched': len(unmatched),
                             'total_unique_rejections': total,
                             'matched_fraction': len(matched) / total if total else None},
        'categories': {category: category_counts[category] for category in CATEGORIES.values()},
        'offsets': {offset: {category: counts[category] for category in CATEGORIES.values()}
                    for offset, counts in sorted(offset_counts.items(), key=lambda item: int(item[0]))},
        'records': records,
        'errors': errors,
        'limits': ['Only reached first disagreements are recorded; all-accepted and stop-truncated '
                   'rounds are excluded.',
                   'Unmatched captures are not attributed; coverage is among reported first disagreements.',
                   'Candidate membership does not give proposal probabilities or conditional tree outcomes.',
                   'Diagnostic timing cannot establish a serving throughput improvement.'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', help='diagnostic stderr log from synthetic fixtures')
    args = parser.parse_args()
    try:
        with open(args.log, encoding='utf-8') as stream:
            result = report(stream)
    except (OSError, UnicodeError) as exc:
        print(json.dumps({'valid': False, 'errors': [{'error': str(exc)}]}))
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result['valid'] else 1


if __name__ == '__main__':
    sys.exit(main())
