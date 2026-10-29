"""Development diagnostic: a fixed torso-view checklist plus clean controls."""
import argparse
import json
from pathlib import Path
import time
from experiments.previewdiff.radiance_critic import RadianceCritic
from experiments.previewdiff.swift_anatomy_probe import content

QUESTION = ('Review torso topology, separately from finger count. For the nearest visible person, '
    'first determine whether the torso is viewed from its front, back, or side. Use shoulder '
    'contours, neck connection, torso midline and hip orientation as evidence. Then check whether '
    'the visible torso surface features are anatomically appropriate for that view and connect '
    'coherently to the head and arms. Nudity, ordinary perspective, clothing and occlusion are not '
    'errors. Return JSON with torso_view (front/back/side/unclear), status (normal/defect/uncertain), '
    'and issue (one concrete visible inconsistency, or empty). Keep the final answer under 60 words.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--private', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cases = json.loads((args.root / 'user-torso-cases-04.json').read_text())['cases']
    for case in json.loads((args.root / 'anatomy-cases-02.json').read_text())['cases']:
        if case['id'] in ('abhuman-60858', 'abhuman-60859', 'abhuman-60860', 'abhuman-60864', 'development-hands'):
            cases.append(case)
    control = args.root / 'back-control-case.json'
    if control.exists():
        cases += json.loads(control.read_text())['cases']
    receipt = {'scope': 'Torso checklist developed after seeing a failed challenge; clean controls test false alarms, not blind generalization.', 'question': QUESTION, 'rows': []}
    receipt['lane'] = 'reserved nonthinking critic' if args.private else 'normal lane with bounded reasoning'
    cfg = json.loads(Path('experiments/previewdiff/radiance-swift-critic-2k.json').read_text())
    with RadianceCritic(cfg) as critic:
        for case in cases:
            part, digest = content(args.root / case['image'], 768, QUESTION)
            body = {'model': 'radiance-swift', 'max_tokens': 128 if args.private else 512,
                'enable_thinking': not args.private, 'reasoning_effort': 'low', 'cache_prompt': False,
                'temperature': 0, 'stream': False, 'messages': [{'role': 'user', 'content': part}]}
            if not args.private:
                body['thinking_token_budget'] = 256
            start = time.monotonic()
            route = '/upstream/radiance-swift-critic-2k/internal/critic/chat/completions' if args.private else '/upstream/radiance-swift/v1/chat/completions'
            raw = critic.request(route, body)
            text = raw['choices'][0]['message'].get('content')
            row = {**case, 'elapsed_s': time.monotonic() - start, 'text': text, 'processed_sha256': digest, 'raw': raw}
            receipt['rows'].append(row)
            (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))
            print(json.dumps({k: row[k] for k in ('id', 'elapsed_s', 'text')}), flush=True)
    receipt['complete'] = True
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
