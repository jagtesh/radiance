#!/usr/bin/env python3
"""Compare complete observed native accepted-token streams for the same greedy request.

This is a correctness comparison of two instrumented runs, not a quality or
performance benchmark. Model identity is checked against recorded checkpoint
hashes and native command paths; the large checkpoint is not rehashed here.
"""
import argparse
import hashlib
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def option(command, name):
    require(command.count(name) == 1, 'Missing or ambiguous native option: ' + name)
    index = command.index(name)
    require(index + 1 < len(command), 'Missing native option value: ' + name)
    return command[index + 1]


def checkpoint(receipt_path, seen=None):
    seen = set() if seen is None else seen
    path = receipt_path.resolve()
    require(path not in seen and len(seen) < 16, 'Invalid model-receipt reference chain')
    seen.add(path)
    receipt = read_json(path)
    model = receipt.get('model')
    if model:
        digest = model.get('sha256', '')
        require(len(digest) == 64 and all(c in '0123456789abcdef' for c in digest),
                'Missing recorded model SHA256')
        require(type(model.get('bytes')) is int and model['bytes'] > 0, 'Invalid model size')
        require(Path(option(receipt['command'], '--model')).resolve() == Path(model['path']).resolve(),
                'Recorded model identity differs from native command')
        return model, seen
    reference = receipt.get('reference_model_receipt')
    require(isinstance(reference, str), 'No recorded checkpoint identity')
    reference_path = Path(reference)
    if not reference_path.is_absolute():
        reference_path = path.parent.parent / reference_path
    model, seen = checkpoint(reference_path, seen)
    require(Path(option(receipt['command'], '--model')).resolve() == Path(model['path']).resolve(),
            'Native model path differs from referenced checkpoint')
    return model, seen


def phase_files(directory, phase):
    if phase in ('hello', 'json'):
        return directory / (phase + '-request.json'), directory / (phase + '-response.json')
    return directory / phase / 'request.json', directory / phase / 'response.json'


def validate_capture(rows, phase, completion_tokens):
    require(type(completion_tokens) is int and completion_tokens > 0, 'No completed output tokens')
    selected = []
    for row in rows:
        require(isinstance(row, dict) and row.get('schema_version') == 1, 'Invalid token-row schema')
        require(isinstance(row.get('phase'), str), 'Missing token phase')
        if row['phase'] == phase:
            selected.append(row)
    require(len(selected) == completion_tokens, 'Token row count differs from response completion_tokens')
    for ordinal, row in enumerate(selected, 1):
        for field in ('token_id', 'native_generated_ordinal', 'ordinal_in_phase', 'slot', 'conv_address', 'job_address'):
            require(type(row.get(field)) is int, 'Missing integer token field: ' + field)
        require(row['token_id'] >= 0 and row['slot'] >= 0, 'Invalid token or slot')
        require(row['conv_address'] > 0 and row['job_address'] > 0, 'Missing conversation/job association')
        require(row['ordinal_in_phase'] == ordinal and row['native_generated_ordinal'] == ordinal,
                'Missing, duplicate or reordered accepted token ordinal')
        require(isinstance(row.get('frame_names'), list) and row['frame_names'] and
                all(isinstance(v, str) for v in row['frame_names']), 'Missing native observation stack')
    require(len({(r['conv_address'], r['job_address'], r['slot']) for r in selected}) == 1,
            'Mixed conversations or jobs in phase')
    return [r['token_id'] for r in selected]


def load_run(directory, phase, token_name, install_name):
    receipt_path = directory / 'receipt.json'
    receipt = read_json(receipt_path)
    model, references = checkpoint(receipt_path)
    require(not (directory / 'token-observer-error.json').exists(), 'Token observer reported an error')
    require(receipt.get('passed') is True and type(receipt.get('returncode')) is int and
            receipt['returncode'] == 0 and receipt.get('runtime801_caught') is False and
            receipt.get('stop_reason') == 'API gates finished' and not receipt.get('api_error'),
            'Run did not pass final API and cleanup gates')
    require(not (directory / 'first-cudart-801.json').exists() and
            not (directory / 'warmup-override-error.json').exists(),
            'Run contains a native runtime or warmup-adapter error')
    install_path = directory / install_name
    install = read_json(install_path)
    require(install.get('schema_version') == 1 and install.get('installed') is True and
            install.get('record_only') is True and
            install.get('installed_before_api_requests') is True, 'Incomplete API token-observer coverage')
    require(receipt.get('actual_inference') is True, 'Run did not establish actual inference')
    command = receipt['command']
    config = {name: option(command, name) for name in
              ('--activations', '--kv-mode', '--max-context', '--max-concurrency')}
    require(config['--max-concurrency'] == '1', 'Token observer scope requires one conversation at a time')
    warmup_path = directory / 'warmup-override.json'
    warmup = None
    if receipt.get('warmup_context_override_requested'):
        warmup = read_json(warmup_path)
        context = int(config['--max-context'])
        require(warmup.get('before') == context and
                warmup.get('after') == receipt['warmup_context_override_requested'] and
                warmup.get('normal_forget_completed') is True and
                all(warmup.get(k) == context for k in
                    ('settings_context_before', 'settings_context_after', 'settings_context_after_forget')),
                'Incomplete warmup override or history-reset evidence')
        for prefix in ('engine_snapshot', 'settings_snapshot'):
            before = warmup.get(prefix + '_sha256_before')
            require(isinstance(before, str) and len(before) == 64 and
                    before == warmup.get(prefix + '_sha256_after'),
                    'Warmup override changed native Engine or Settings')
    engine_hash = receipt.get('engine_sha256')
    require(isinstance(engine_hash, str) and len(engine_hash) == 64, 'Missing engine identity')
    require(install.get('executable_sha256') == engine_hash, 'Token observer used a different engine')
    for field in ('engine_sha256_after', 'isolated_engine_sha256_after'):
        require(receipt.get(field) == engine_hash, 'Missing or changed final engine identity')
    if 'engine_sha256_before' in receipt:
        require(receipt['engine_sha256_before'] == engine_hash, 'Engine identity changed during run')
    request_path, response_path = phase_files(directory, phase)
    request, response = read_json(request_path), read_json(response_path)
    require(request.get('temperature') == 0, 'Exact-token comparison requires explicit greedy temperature zero')
    require(response.get('error') is None and len(response.get('choices', [])) == 1, 'Invalid generation response')
    choice = response['choices'][0]
    require(choice.get('finish_reason') in ('stop', 'length'), 'Generation did not finish normally')
    require(type(response.get('usage', {}).get('prompt_tokens')) is int and
            response['usage']['prompt_tokens'] > 0, 'Missing prompt token count')
    token_path = directory / token_name
    rows = [json.loads(line) for line in token_path.read_text().splitlines() if line.strip()]
    tokens = validate_capture(rows, phase, response.get('usage', {}).get('completion_tokens'))
    files = references | {install_path.resolve(), request_path.resolve(), response_path.resolve(), token_path.resolve()}
    if warmup is not None:
        files.add(warmup_path.resolve())
    return dict(model=model, config=config, engine_sha256=engine_hash,
                request=request, response=response, tokens=tokens, files=files,
                execution_control=dict(command=command,
                    warmup_fields={k: v for k, v in receipt.items() if 'warmup' in k.lower()},
                    warmup_override=warmup))


def compare(left, right):
    require((left['model']['sha256'], left['model']['bytes']) ==
            (right['model']['sha256'], right['model']['bytes']), 'Different recorded checkpoints')
    require(left['engine_sha256'] == right['engine_sha256'], 'Different native engine binaries')
    require(left['config'] == right['config'], 'Different target activation, KV or context settings')
    require(left['request'] == right['request'], 'Different request, prompt, model or sampling settings')
    a, b = left['response'], right['response']
    require(a['usage'].get('prompt_tokens') == b['usage'].get('prompt_tokens'), 'Different prompt token counts')
    require(a['choices'][0]['finish_reason'] == b['choices'][0]['finish_reason'], 'Different finish reasons')
    ta, tb = left['tokens'], right['tokens']
    first = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), None)
    if first is None and len(ta) != len(tb):
        first = min(len(ta), len(tb))
    result = dict(exact_token_match=first is None, left_tokens=len(ta), right_tokens=len(tb),
                  first_mismatch_ordinal=None if first is None else first + 1)
    if first is not None:
        result.update(left_token=ta[first] if first < len(ta) else None,
                      right_token=tb[first] if first < len(tb) else None)
    require(a['choices'][0]['message'] == b['choices'][0]['message'] or first is not None,
            'Equal tokens but different returned message; inspect decoding or response metadata')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--left', type=Path, required=True)
    parser.add_argument('--right', type=Path, required=True)
    parser.add_argument('--phase', choices=('hello', 'json', 'code-greedy'), default='code-greedy')
    parser.add_argument('--tokens', default='accepted-tokens.jsonl')
    parser.add_argument('--install', default='token-observer-install.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(passed=False, scope=__doc__, phase=args.phase, throughput_valid=False,
                  comparator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    try:
        left, right = [load_run(p, args.phase, args.tokens, args.install) for p in (args.left, args.right)]
        report['comparison'] = compare(left, right)
        report['recorded_checkpoint_sha256'] = left['model']['sha256']
        report['execution_controls'] = dict(left=left['execution_control'], right=right['execution_control'])
        report['inputs_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(left['files'] | right['files'])}
        report['passed'] = report['comparison']['exact_token_match']
    except (ValueError, OSError, KeyError, TypeError) as exc:
        report['error'] = str(exc)
    (args.out / 'receipt.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
