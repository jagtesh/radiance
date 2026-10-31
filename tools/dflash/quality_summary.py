#!/usr/bin/env python3
"""Report completed answers separately from capped output and quality assessments."""
import argparse
import json
from pathlib import Path


def summarize(directory):
    measurements = directory/'measurements'
    prompts = json.loads((measurements/'prompts.json').read_text())
    rows = []
    for prompt in prompts:
        for mode in ('greedy', 'sampled'):
            name = f"{prompt['id']}-{mode}-0"
            path = measurements/(name+'.json')
            row = {'id': name, 'status': 'pending', 'quality_passed': False}
            if path.exists():
                sample = json.loads(path.read_text())
                stop = sample.get('final', {}).get('stop_type')
                text = sample.get('output_text', '')
                answer = text.partition('</think>')[2].strip()
                row.update(tokens=len(sample.get('tokens', [])), stop_type=stop,
                           final_answer_present=bool(answer))
                row['status'] = ('failed' if not sample.get('ok') else
                                 'capped' if stop == 'limit' else
                                 'completed' if stop == 'eos' and answer else 'incomplete')
                assessment = directory/'quality'/(name+'.json')
                if assessment.exists():
                    evidence = json.loads(assessment.read_text())
                    matched = evidence.get('output_sha256') == sample.get('output_sha256')
                    row['assessment_matches_output'] = matched
                    row['assessment'] = evidence
                    row['quality_passed'] = (matched and row['status'] == 'completed' and
                                             evidence.get('quality_passed') is True)
            rows.append(row)
    return {'answers': rows, 'all_completed': all(r['status'] == 'completed' for r in rows),
            'quality_passed': bool(rows) and all(r['quality_passed'] for r in rows),
            'scope': 'Natural EOS and a final answer are completion checks only. Quality requires a separate assessment tied to the exact output hash. This is not a throughput qualification.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    result = summarize(args.directory)
    (args.directory/'quality-summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'answers'}, indent=2))
