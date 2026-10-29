"""Blind body-structure challenge: retain specific evidence, not only verdicts."""
import argparse
import json
from pathlib import Path
import time
from experiments.previewdiff.critic import MacCritic
from experiments.previewdiff.radiance_critic import RadianceCritic
from experiments.previewdiff.swift_anatomy_probe import content

QUESTION = ('Inspect this image for visible anatomical or body-structure errors. '
    'Trace the ownership and orientation of body parts across people. Normal occlusion, '
    'perspective and nudity are not defects. Identify the most concrete visible anatomical '
    'inconsistency and its location, or state that no clear defect is visible. '
    'Return only JSON {"status":"normal|defect|uncertain","issue":"specific visible evidence",'
    '"location":"where in the image"}. Do not invent abnormalities.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('swift', 'native'), required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(args.config.read_text())
    manifest = json.loads(args.cases.read_text())
    receipt = {'scope': manifest['scope'], 'question': QUESTION, 'backend': args.backend, 'rows': []}
    factory = RadianceCritic if args.backend == 'swift' else MacCritic
    with factory(cfg) as critic:
        receipt['readiness'] = critic.ready
        for case in manifest['cases']:
            for size in (512, 768, 1024):
                part, digest = content(args.cases.parent / case['image'], size, QUESTION)
                body = {'model': cfg['backend_model'] if args.backend == 'swift' else cfg['remote']['model'],
                    'max_tokens': 128, 'temperature': 0, 'stream': False, 'enable_thinking': False,
                    'cache_prompt': False, 'messages': [{'role': 'user', 'content': part}]}
                start = time.monotonic()
                if args.backend == 'swift':
                    raw = critic.request('/upstream/radiance-swift-critic-2k/internal/critic/chat/completions', body)
                else:
                    critic.process.stdin.write((json.dumps(body) + '\n').encode())
                    critic.process.stdin.flush()
                    raw = critic.receive()['response']
                text = raw['choices'][0]['message']['content']
                record = {**case, 'size': size, 'processed_sha256': digest,
                    'elapsed_s': time.monotonic() - start, 'text': text, 'raw': raw}
                receipt['rows'].append(record)
                (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))
                print(json.dumps({key: record[key] for key in ('id', 'size', 'elapsed_s', 'text')}), flush=True)
    receipt['complete'] = True
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
