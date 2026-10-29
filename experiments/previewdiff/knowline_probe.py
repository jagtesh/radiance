"""Research-only KnowLine choice scoring with original weights and publisher prompts.

Requires the Mac's mlx-vlm environment. This does not start a server or change a
generation workflow. Label probabilities are conditional on the offered options;
they are not measured probabilities that an anatomy verdict is correct.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--validate-head', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    manifest = json.loads(args.cases.read_text())
    for image in manifest['images'].values():
        path = args.cases.parent / image['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == image['sha256']

    import mlx.core as mx
    from mlx_vlm.utils import load, prepare_inputs

    # Use the pinned publisher's exact rendering, labels, and probability rule.
    sys.path.insert(0, str(args.model.resolve()))
    from knowline_layout import Layout, labels_and_ids, render_request
    from knowline_server import confidence, softmax

    start = time.monotonic()
    model, processor = load(str(args.model), lazy=False, strict=True)
    mx.eval(model.parameters())
    load_s = time.monotonic() - start
    labels, token_ids = labels_and_ids(processor)
    index = json.loads((args.model / 'model.safetensors.index.json').read_text())
    key = 'model.language_model.norm.weight'
    raw = mx.load(str(args.model / index['weight_map'][key]))
    expected = raw[key] + 1.0
    actual = model.language_model.model.norm.weight
    norm_error = float(mx.max(mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))).item())
    assert norm_error == 0, 'Publisher final-norm temperature was not preserved'
    del raw, expected
    receipt = {
        'scope': manifest['scope'], 'model': manifest['model'],
        'revision': manifest['revision'], 'backend': 'mlx-vlm reference, original BF16 weights',
        'versions': {name: importlib.metadata.version(name) for name in ('mlx', 'mlx-vlm', 'transformers')},
        'platform': platform.platform(), 'load_s': load_s,
        'folded_temperature': 1.5, 'extra_temperature': 1.0,
        'final_norm_conversion_max_error': norm_error,
        'head': 'Selected tied-embedding rows projected in FP32; no text decoding',
        'cache': 'Fresh full vision and language prefill per question; no cross-request KV reuse',
        'publisher_code_sha256': {
            name: hashlib.sha256((args.model / name).read_bytes()).hexdigest()
            for name in ('knowline_server.py', 'knowline_layout.py')},
        'cases_sha256': hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        'probe_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'images': manifest['images'], 'rows': [],
    }
    save(args.output / 'receipt.json', receipt)

    def score(case, rotation):
        image = args.cases.parent / manifest['images'][case['image']]['file']
        state = [{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': str(image.resolve())}},
            {'type': 'text', 'text': 'Inspect the supplied image using only visible evidence.'}]}]
        rendered = render_request({'state': state, 'questions': {'q': case['question']}},
            processor, Layout(read_twice=True), rotations=(rotation,), labels=labels)
        assert not rendered['twice'], 'Images must not use read-twice'
        text, keys = rendered['prompts']['q'][rotation]
        started = time.monotonic()
        inputs = prepare_inputs(processor, images=[str(image)], prompts=text,
                                add_special_tokens=False)
        ids = inputs.pop('input_ids')
        n_input = int(ids.shape[-1])
        assert n_input <= 2048, f'Expanded input exceeds critic budget: {n_input}'
        prepared = time.monotonic()
        # The hidden state includes the model's final norm, including its folded
        # calibration temperature. Project just the allowed label rows in FP32,
        # matching the publisher's FP32-head intent without a full-vocab tensor.
        output = model(ids, cache=None, return_hidden=True, skip_logits=True, **inputs)
        hidden = output.hidden_states[-1][:, -1, :].astype(mx.float32)
        rows = model.language_model.model.embed_tokens.weight[
            mx.array(token_ids[:len(keys)])].astype(mx.float32)
        logits = (hidden @ rows.T)[0]
        mx.eval(logits)
        if args.validate_head and 'head_validation' not in receipt:
            full = (hidden @ model.language_model.model.embed_tokens.weight.astype(mx.float32).T)[0]
            selected = full[mx.array(token_ids[:len(keys)])]
            error = float(mx.max(mx.abs(selected - logits)).item())
            assert error < 1e-4, f'Selected label projection differs from full-vocabulary head: {error}'
            receipt['head_validation'] = {'full_vocabulary_vs_selected_max_logit_error': error}
            del full, selected
        elapsed = time.monotonic() - started
        values = logits.tolist()
        probs = softmax(values)
        distribution = dict(zip(keys, probs))
        selected = max(distribution, key=distribution.get)
        ranked = sorted(probs, reverse=True)
        record = {
            'id': case['id'], 'image': case['image'], 'rotation': rotation,
            'question': case['question'], 'expected': case['expected'], 'kind': case['kind'],
            'choice': selected, 'correct': selected == case['expected'],
            'probabilities': distribution, 'top_probability': max(probs),
            'margin': ranked[0] - ranked[1], 'publisher_entropy_confidence': confidence(probs),
            'label_keys_in_order': keys, 'label_token_ids': token_ids[:len(keys)],
            'label_logits': values, 'input_tokens': n_input, 'elapsed_s': elapsed,
            'preprocessing_s': prepared - started,
            'prompt_sha256': hashlib.sha256(text.encode()).hexdigest(),
        }
        save(args.output / (case['id'] + '-r' + str(rotation) + '.json'), record)
        (args.output / (case['id'] + '-r' + str(rotation) + '.prompt.txt')).write_text(text)
        del output, hidden, rows, logits, inputs, ids
        mx.clear_cache()
        return record

    # Keep the warm-up outside accuracy/order/latency summaries.
    warmup = score(manifest['cases'][0], manifest['rotations'][0])
    receipt['warmup'] = warmup
    save(args.output / 'receipt.json', receipt)
    for rotation in manifest['rotations']:
        for case in manifest['cases']:
            row = score(case, rotation)
            receipt['rows'].append(row)
            save(args.output / 'receipt.json', receipt)
            print(json.dumps({key: row[key] for key in
                ('id', 'rotation', 'choice', 'correct', 'top_probability', 'elapsed_s')}), flush=True)
    receipt['peak_memory_bytes'] = mx.get_peak_memory()
    receipt['correct_rows'] = sum(row['correct'] for row in receipt['rows'])
    receipt['high_confidence_wrong'] = [
        {'id': row['id'], 'rotation': row['rotation'], 'probability': row['top_probability']}
        for row in receipt['rows'] if not row['correct'] and row['top_probability'] >= .9]
    receipt['option_order_changes'] = [case['id'] for case in manifest['cases']
        if len({r['choice'] for r in receipt['rows'] if r['id'] == case['id']}) > 1]
    save(args.output / 'receipt.json', receipt)
    print(json.dumps({key: receipt[key] for key in
        ('correct_rows', 'high_confidence_wrong', 'option_order_changes', 'peak_memory_bytes')}), flush=True)


if __name__ == '__main__':
    main()
