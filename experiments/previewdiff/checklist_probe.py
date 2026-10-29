"""Reusable research checklist probe; all quality labels require evidence review."""
import argparse
import json
from pathlib import Path
import time
from experiments.previewdiff.critic import MacCritic
from experiments.previewdiff.radiance_critic import RadianceCritic
from experiments.previewdiff.swift_anatomy_probe import content

SCHEMA = {'type': 'object', 'additionalProperties': False,
    'properties': {'status': {'type': 'string', 'enum': ['normal', 'defect', 'uncertain']},
                   'issue': {'type': 'string'}, 'location': {'type': 'string'}},
    'required': ['status', 'issue', 'location']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('swift', 'native'), required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reasoning-budget', type=int, default=0, choices=(0, 128, 256))
    parser.add_argument('--strict-json', action='store_true')
    parser.add_argument('--size', type=int, default=768)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.cases.read_text())
    cfg = json.loads(args.config.read_text())
    receipt = {'scope': manifest['scope'], 'question': manifest['question'], 'backend': args.backend,
        'reasoning_budget': args.reasoning_budget, 'strict_json': args.strict_json,
        'size': args.size, 'rows': []}
    factory = RadianceCritic if args.backend == 'swift' else MacCritic
    with factory(cfg) as critic:
        receipt['readiness'] = critic.ready
        for case in manifest['cases']:
            part, digest = content(args.cases.parent / case['image'], args.size, manifest['question'])
            body = {'model': cfg['backend_model'] if args.backend == 'swift' else cfg['remote']['model'],
                'max_tokens': 512 if args.reasoning_budget else 128, 'temperature': 0, 'stream': False,
                'enable_thinking': bool(args.reasoning_budget), 'cache_prompt': False,
                'messages': [{'role': 'user', 'content': part}]}
            if args.reasoning_budget:
                body.update(thinking_token_budget=args.reasoning_budget, reasoning_effort='low')
            if args.strict_json:
                body['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'anatomy_review',
                    'strict': True, 'schema': SCHEMA}}
            start = time.monotonic()
            if args.backend == 'swift':
                route = '/upstream/radiance-swift/v1/chat/completions' if args.reasoning_budget else '/upstream/radiance-swift-critic-2k/internal/critic/chat/completions'
                raw = critic.request(route, body)
            else:
                critic.process.stdin.write((json.dumps(body) + '\n').encode())
                critic.process.stdin.flush()
                raw = critic.receive()['response']
            text = raw['choices'][0]['message'].get('content')
            parsed = None
            try:
                parsed = json.loads(text)
            except (ValueError, TypeError):
                pass
            row = {**case, 'elapsed_s': time.monotonic() - start, 'text': text, 'parsed': parsed,
                'processed_sha256': digest, 'raw': raw}
            receipt['rows'].append(row)
            (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))
            print(json.dumps({k: row[k] for k in ('id', 'elapsed_s', 'text')}), flush=True)
    receipt['complete'] = True
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
