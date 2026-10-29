"""Diagnostic only: compare short reasoning on the resident normal lane.

This does not change the private critic's limits or serving configuration.
It cannot be used inside a tool call holding the sole normal slot.
"""
import argparse
import json
from pathlib import Path
import time
from experiments.previewdiff.radiance_critic import RadianceCritic
from experiments.previewdiff.swift_anatomy_probe import content
from experiments.previewdiff.body_challenge_probe import QUESTION as BODY_QUESTION
from experiments.previewdiff.native_hand_count_probe import QUESTION as HAND_QUESTION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--private', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(Path('experiments/previewdiff/radiance-swift-critic-2k.json').read_text())
    rows = []
    for filename, question in [('user-torso-cases-04.json', BODY_QUESTION), ('controlled-cases-03.json', HAND_QUESTION)]:
        for case in json.loads((args.root / filename).read_text())['cases']:
            rows.append((case, question))
    receipt = {'scope': 'Short-reasoning diagnostic, resident normal lane, no service configuration changes. Not the production critic lane.', 'rows': []}
    if args.private:
        receipt['scope'] = 'Paired nonthinking diagnostic on the reserved private critic lane with existing hard limits.'
    with RadianceCritic(cfg) as critic:
        for case, question in rows:
            part, digest = content(args.root / case['image'], 768, question)
            body = {'model': 'radiance-swift', 'max_tokens': 128 if args.private else 512,
                'reasoning_effort': 'low', 'enable_thinking': not args.private, 'temperature': 0,
                'cache_prompt': False, 'stream': False, 'messages': [{'role': 'user', 'content': part}]}
            if not args.private:
                body['thinking_token_budget'] = 256
            start = time.monotonic()
            route = '/upstream/radiance-swift-critic-2k/internal/critic/chat/completions' if args.private else '/upstream/radiance-swift/v1/chat/completions'
            raw = critic.request(route, body)
            text = raw['choices'][0]['message'].get('content')
            record = {**case, 'elapsed_s': time.monotonic() - start, 'text': text,
                'processed_sha256': digest, 'raw': raw}
            receipt['rows'].append(record)
            (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))
            print(json.dumps({k: record[k] for k in ('id', 'elapsed_s', 'text')}), flush=True)
    receipt['complete'] = True
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
