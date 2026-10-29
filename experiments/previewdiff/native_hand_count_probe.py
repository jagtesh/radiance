"""Short native Mac hand-count diagnostic with explicit visible-digit labels."""
import argparse
import json
from pathlib import Path
import time

from experiments.previewdiff.critic import MacCritic
from experiments.previewdiff.swift_anatomy_probe import content

QUESTION = ('Trace the outside silhouette of this hand from one side of its wrist to the other. '
    'Count each distinct fingertip, including the thumb. Count the visible tips, not the gaps '
    'between fingers. Do not assume the usual human finger count. '
    'Return only JSON {"digits":N} with the actual integer, or {"digits":null} if occluded.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(args.config.read_text())
    manifest = json.loads(args.cases.read_text())
    receipt = {'scope': manifest['scope'], 'question': QUESTION, 'image_max_size': 512, 'rows': []}
    with MacCritic(cfg) as critic:
        receipt['readiness'] = critic.ready
        for case in manifest['cases']:
            part, digest = content(args.cases.parent / case['image'], 512, QUESTION)
            body = {'model': cfg['remote']['model'], 'max_tokens': 32, 'temperature': 0,
                'enable_thinking': False, 'stream': False,
                'messages': [{'role': 'user', 'content': part}]}
            start = time.monotonic()
            critic.process.stdin.write((json.dumps(body) + '\n').encode())
            critic.process.stdin.flush()
            result = critic.receive()
            raw = result.get('response', {})
            text = raw['choices'][0]['message']['content'].strip()
            if text.startswith('```') and text.endswith('```'):
                text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
            digits = None
            try:
                digits = json.loads(text)['digits']
            except (ValueError, KeyError):
                pass
            record = {**case, 'actual_digits': digits, 'correct': digits == case['digits'],
                'elapsed_s': time.monotonic() - start, 'processed_sha256': digest, 'raw': raw}
            receipt['rows'].append(record)
            (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))
            print(json.dumps({k: record[k] for k in ('id', 'digits', 'actual_digits', 'correct', 'elapsed_s')}), flush=True)
    receipt['complete'] = True
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
