"""One checkpoint, one unchanged control and at most one feedback branch.

This is inspired by preview-guided latent search, not a reproduction or a claim
of PreviewDiff's results. Final images, reviews and failures are retained.
"""
import json
from pathlib import Path
import time

from .critic import CriticError


def save_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def assess(critic, image, prompt, stage):
    try:
        return critic.review(image, prompt, stage=stage)
    except (CriticError, OSError, ValueError) as error:
        return {'error': str(error), 'raw': getattr(error, 'raw', None)}


def run_search(backend, critic, *, prompt, seed, steps, checkpoint, output):
    if (type(seed) is not int or not 0 <= seed < 2**53
            or type(steps) is not int or not 3 <= steps <= 100
            or type(checkpoint) is not int or not 1 <= checkpoint < steps):
        raise ValueError('Use seed 0..2^53-1, 3..100 steps and an interior checkpoint')
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 18000:
        raise ValueError('Prompt must contain 1..18000 characters')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    receipt = {'scope': 'One-checkpoint preview-guided research; quality not certified',
        'prompt': prompt, 'seed': seed, 'steps': steps, 'checkpoint': checkpoint,
        'backend': backend.identity, 'critic': critic.ready,
        'status': 'running', 'candidates': [], 'timings_s': {}}
    started = time.monotonic()
    save_json(output / 'result.json', receipt)
    try:
        prefix_started = time.monotonic()
        state, denoised = backend.prefix(prompt, seed, steps, checkpoint)
        receipt['timings_s']['prefix'] = time.monotonic() - prefix_started
        preview = backend.decode(denoised)
        (output / 'preview.png').write_bytes(preview)
        receipt['preview'] = assess(critic, preview, prompt, 'preview')
        save_json(output / 'result.json', receipt)

        def finish(name, generate, branch_prompt, branch_seed, start_step, add_noise):
            before = time.monotonic()
            image = backend.decode(generate())
            (output / (name + '.png')).write_bytes(image)
            row = {'name': name, 'image': name + '.png', 'prompt': branch_prompt,
                'seed': branch_seed, 'start_step': start_step, 'add_noise': add_noise,
                'generation_and_decode_s': time.monotonic() - before}
            receipt['candidates'].append(row)
            save_json(output / 'result.json', receipt)
            # Compare every finished image against the ORIGINAL scene request.
            row['review'] = assess(critic, image, prompt, 'final')
            save_json(output / 'result.json', receipt)

        finish('control', lambda: backend.resume(state, prompt, seed, steps, checkpoint),
               prompt, seed, checkpoint, False)
        preview_review = receipt['preview'].get('assessment', {})
        if preview_review.get('verdict') == 'defective':
            correction = preview_review['correction'].strip()
            corrected_prompt = (prompt + '\nPreserve the requested scene and style. '
                                'Desired visible structure: ' + correction)
            branch_seed = (seed + 1) % 2**53
            rewind = max(0, checkpoint - 1)
            finish('feedback', lambda: backend.renoise(denoised, corrected_prompt,
                   branch_seed, steps, rewind), corrected_prompt, branch_seed, rewind, True)
        candidates = receipt['candidates']

        def rank(row):
            assessment = row['review'].get('assessment', {})
            return (assessment.get('verdict') == 'acceptable', assessment.get('score', -1))

        selected = max(candidates, key=rank)
        verdict = selected['review'].get('assessment', {}).get('verdict')
        receipt.update(status='completed', selected=selected['image'],
            accepted=verdict == 'acceptable', needs_review=verdict != 'acceptable',
            denoiser_steps=steps + sum(steps - c['start_step'] for c in candidates[1:]))
        return receipt
    except BaseException as error:
        receipt.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        receipt['timings_s']['total'] = time.monotonic() - started
        save_json(output / 'result.json', receipt)
