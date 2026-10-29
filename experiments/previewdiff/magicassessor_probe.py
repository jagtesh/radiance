"""Isolated Mac MLX reference probe for the artifact-trained MagicAssessor.

Uses the publisher's assessment prompt unchanged. Optional compact questions
are reported separately. No production tools or model lifecycle are modified.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import time


def assessment(text):
    start = text.rfind('\\boxed{')
    if start < 0:
        return None
    start += len('\\boxed{')
    depth = 1
    for pos in range(start, len(text)):
        depth += (text[pos] == '{') - (text[pos] == '}')
        if depth == 0:
            value = text[start:pos].strip()
            for parser in (json.loads, ast.literal_eval):
                try:
                    answer = parser(value)
                    if isinstance(answer, dict) and type(answer.get('Whether Normal')) is bool:
                        return answer
                except (ValueError, SyntaxError, TypeError):
                    pass
            return None
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--publisher', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import mlx.core as mx
    from mlx_vlm import generate
    from mlx_vlm.utils import load
    publisher_path = args.publisher / 'base_info.py'
    # The publisher bundles optional benchmark graders in this module. Execute
    # only the inspected constant definitions and prompt function; this keeps
    # their prompt exact without installing unrelated grading dependencies.
    tree = ast.parse(publisher_path.read_text())
    needed = {'type_definition_en', 'answer_example_en'}
    nodes = [node for node in tree.body if
             (isinstance(node, ast.FunctionDef) and node.name == 'get_prompt') or
             (isinstance(node, ast.Assign) and any(
                 isinstance(target, ast.Name) and target.id in needed for target in node.targets))]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(publisher_path), 'exec'), namespace)
    get_prompt = namespace['get_prompt']

    manifest = json.loads(args.cases.read_text())
    start = time.monotonic()
    model, processor = load(str(args.model), lazy=False, strict=True)
    receipt = {'scope': manifest['scope'], 'backend': 'Mac installed MLX-VLM reference',
        'model': 'wj-inf/MagicAssessor-7B', 'revision': '772c51b9be8e3165945072f70defd8360a1fe86a',
        'quantization': 'MLX affine Q6 group64 text; source-precision vision/norms',
        'publisher_prompt_source_sha256': hashlib.sha256(publisher_path.read_bytes()).hexdigest(),
        'load_s': time.monotonic() - start, 'rows': []}
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    for case in manifest['cases']:
        image = args.cases.parent / case['image']
        assert hashlib.sha256(image.read_bytes()).hexdigest() == case['sha256']
        text = get_prompt(case['scene']) if case['mode'] == 'publisher' else case['question']
        messages = [{'role': 'system', 'content': 'You are a helpful assistant.'},
            {'role': 'user', 'content': [{'type': 'text', 'text': text}, {'type': 'image'}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        start = time.monotonic()
        result = generate(model, processor, prompt, image=[str(image)], temperature=0,
                          max_tokens=case.get('max_tokens', 1024), verbose=False)
        elapsed = time.monotonic() - start
        parsed = assessment(result.text) if case['mode'] == 'publisher' else None
        record = {**case, 'text': result.text, 'assessment': parsed,
            'elapsed_s': elapsed, 'prompt_tokens': result.prompt_tokens,
            'generated_tokens': result.generation_tokens, 'finish_reason': result.finish_reason,
            'prompt_tps': result.prompt_tps, 'generation_tps': result.generation_tps,
            'cached_tokens': result.cached_tokens, 'peak_memory_gb': result.peak_memory,
            'correct': parsed['Whether Normal'] == case['expected_normal'] if parsed is not None else None}
        receipt['rows'].append(record)
        (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        (args.output / (case['id'] + '.prompt.txt')).write_text(prompt)
        print(json.dumps({k: record[k] for k in ('id', 'assessment', 'correct', 'elapsed_s',
            'prompt_tokens', 'generated_tokens', 'finish_reason')}), flush=True)
        mx.clear_cache()
    receipt['complete'] = True
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
