"""Research-only anatomy review on the already resident private critic route."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import time

from PIL import Image
from experiments.previewdiff.radiance_critic import RadianceCritic

QUESTION = ('Assess ONLY visible human anatomy in this image. Look for extra or fused digits, '
    'extra or disconnected limbs, or impossible body connections. Clothing, image edges, '
    'normal grips, occlusion and stylized artwork are not defects by themselves. '
    'Count visible fingertips before alleging extra digits; include the thumb. '
    'Use defect only for a visible anatomical error, normal when no error is visible, '
    'and uncertain when suspicious anatomy cannot be resolved. '
    'Return only JSON: {"status":"normal"} or {"status":"defect"} or {"status":"uncertain"}.')


def content(path, size, text):
    with Image.open(path) as source:
        frame = source.convert('RGB')
        frame.thumbnail((size, size))
        buffer = io.BytesIO()
        frame.save(buffer, format='PNG')
    png = buffer.getvalue()
    return [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png).decode()}},
            {'type': 'text', 'text': text}], hashlib.sha256(png).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fewshot', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cases = json.loads(args.cases.read_text())
    cfg = json.loads(Path('experiments/previewdiff/radiance-swift-critic-2k.json').read_text())
    receipt = {'scope': cases['scope'], 'question': QUESTION, 'fewshot': args.fewshot, 'rows': []}
    examples = []
    if args.fewshot:
        for name, status in [('hands-left.png', 'normal'), ('six-digit-left.png', 'defect')]:
            part, digest = content(args.cases.parent / 'images' / name, 256, QUESTION)
            examples.extend([{'role': 'user', 'content': part},
                             {'role': 'assistant', 'content': json.dumps({'status': status})}])
    with RadianceCritic(cfg) as critic:
        for case in cases['cases']:
            # Training examples and the photos they came from are development cases.
            part, digest = content(args.cases.parent / case['image'], 768, QUESTION)
            body = {'model': 'radiance-swift', 'max_tokens': 24, 'temperature': 0, 'stream': False,
                'enable_thinking': False, 'cache_prompt': False,
                'messages': examples + [{'role': 'user', 'content': part}]}
            start = time.monotonic()
            raw = critic.request('/upstream/radiance-swift-critic-2k/internal/critic/chat/completions', body)
            elapsed = time.monotonic() - start
            text = raw['choices'][0]['message']['content'].strip()
            if text.startswith('```') and text.endswith('```'):
                text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
            status = None
            try:
                status = json.loads(text)['status']
                assert status in ('normal', 'defect', 'uncertain')
            except (ValueError, KeyError, AssertionError):
                pass
            record = {**case, 'actual': status, 'correct': status == case['expected'],
                'elapsed_s': elapsed, 'processed_sha256': digest, 'raw': raw}
            receipt['rows'].append(record)
            (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
            print(json.dumps({key: record[key] for key in ('id', 'expected', 'actual', 'correct', 'elapsed_s')}), flush=True)
    receipt['complete'] = True
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
