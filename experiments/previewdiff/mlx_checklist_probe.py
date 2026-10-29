"""Pinned Mac MLX reference candidate with bounded, case-specific checklists."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--thinking', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import mlx.core as mx
    from mlx_vlm import generate
    from mlx_vlm.utils import load
    manifest = json.loads(args.cases.read_text())
    start = time.monotonic()
    model, processor = load(str(args.model), lazy=False, strict=True)
    receipt = {'scope': manifest['scope'], 'backend': 'installed Mac MLX-VLM reference',
        'model_path': str(args.model), 'thinking': args.thinking,
        'load_s': time.monotonic() - start, 'rows': []}
    for row in manifest['cases']:
        path = args.cases.parent / row['image']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
        question = row.get('question', manifest.get('question'))
        messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': question}]}]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True,
            tokenize=False, enable_thinking=args.thinking)
        kwargs = {'temperature': 0, 'max_tokens': 512 if args.thinking else 256,
                  'enable_thinking': args.thinking}
        if args.thinking:
            kwargs['thinking_budget'] = 256
            if model.config.model_type == 'gemma4':
                kwargs['thinking_start_token'] = '<|channel>'
                kwargs['thinking_end_token'] = '<channel|>'
        start = time.monotonic()
        result = generate(model, processor, prompt, image=[str(path)], verbose=False, **kwargs)
        elapsed = time.monotonic() - start
        record = {**row, 'text': result.text, 'elapsed_s': elapsed,
            'prompt_tokens': result.prompt_tokens, 'generated_tokens': result.generation_tokens,
            'finish_reason': result.finish_reason, 'prompt_tps': result.prompt_tps,
            'generation_tps': result.generation_tps, 'cached_tokens': result.cached_tokens,
            'peak_memory_gb': result.peak_memory}
        receipt['rows'].append(record)
        (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))
        (args.output / (row['id'] + '.prompt.txt')).write_text(prompt)
        print(json.dumps({k: record[k] for k in ('id', 'elapsed_s', 'prompt_tokens', 'generated_tokens', 'finish_reason', 'text')}), flush=True)
        mx.clear_cache()
    receipt['complete'] = True
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
