#!/usr/bin/env python3
"""Exercise an isolated Glimmer server from config; never alter llama-swap.

Run only after the GPU has been made available. The configured disabled profile
is read as a launch specification; this does not enable it in the catalog.
Evidence and complete server logs remain under the configured output directory.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference_service.config import load, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'deploy/radiance-update/glimmer/validation.json')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    profile = load(ROOT / cfg['profile'])
    if profile['kind'] != 'radiance':
        raise ValueError('Validation requires a native Radiance profile')
    output = ROOT / cfg['output_directory'] / time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    output.mkdir(parents=True)
    base = f'http://127.0.0.1:{cfg["port"]}'
    # Do not accidentally send tests to an already resident service.
    import socket
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', cfg['port']))
    evidence = {'config': str(args.config), 'profile': cfg['profile'], 'modes': {}, 'router_changed': False}
    def save():
        (output / 'results.json').write_text(json.dumps(evidence, indent=2) + '\n')
    def request(path, body=None):
        req = urllib.request.Request(base + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={'Content-Type': 'application/json'})
        try:
            return urllib.request.urlopen(req, timeout=cfg['request_timeout'])
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f'{path}: HTTP {exc.code}: {exc.read().decode()}') from exc
    def chat(body):
        body = {'model': profile['id'], 'temperature': 0, 'max_tokens': cfg['max_tokens'],
                'reasoning_effort': cfg['reasoning_effort'], **body}
        with request('/v1/chat/completions', body) as response:
            if not body.get('stream'):
                return json.load(response)
            content, reasoning, calls, chunks = '', '', {}, []
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                data = line[6:].strip()
                if data == b'[DONE]':
                    break
                event = json.loads(data); chunks.append(event)
                for choice in event.get('choices', []):
                    delta = choice.get('delta', {})
                    content += delta.get('content') or ''
                    reasoning += delta.get('reasoning_content') or ''
                    for call in delta.get('tool_calls', []):
                        dest = calls.setdefault(call['index'], {'name': '', 'arguments': ''})
                        for field in ('name', 'arguments'):
                            dest[field] += call.get('function', {}).get(field) or ''
            return {'content': content, 'reasoning_content': reasoning,
                    'tool_calls': list(calls.values()), 'chunks': chunks}
    try:
        for mode in cfg['modes']:
            if mode not in ('target-only', 'dflash2'):
                raise ValueError('Unknown validation mode: ' + mode)
            command = resolve(profile['command'], port=cfg['port'])
            if mode == 'target-only':
                command += ['--max-spec', '0']
            env = os.environ.copy()
            env.update({key: value.format(root=str(ROOT)) for key, value in profile.get('environment', {}).items()})
            record = evidence['modes'][mode] = {'command': command, 'cases': {}}
            save()
            print('Starting', mode, 'log:', output / (mode + '.log'), flush=True)
            with (output / (mode + '.log')).open('wb') as log:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=log, start_new_session=True)
                try:
                    deadline = time.monotonic() + cfg['startup_timeout']
                    while True:
                        if process.poll() is not None:
                            raise RuntimeError(f'{mode} exited during startup: {process.returncode}; see server log')
                        try:
                            with urllib.request.urlopen(base + '/health', timeout=2) as response:
                                if response.status == 200:
                                    break
                        except (urllib.error.URLError, TimeoutError):
                            pass
                        if time.monotonic() >= deadline:
                            raise RuntimeError(mode + ' readiness timed out')
                        time.sleep(1)
                    with request('/props') as response:
                        props = json.load(response)
                    record['props'] = props
                    assert props['default_generation_settings']['n_ctx'] == cfg['expected_context'], props
                    assert props['chat_template_caps']['supports_parallel_tool_calls'] is False, props
                    assert props['chat_template_caps']['supports_tools'] is True, props
                    assert props['chat_template_caps']['supports_tool_calls'] is True, props
                    assert props['modalities']['vision'] is False, props
                    corpus = (ROOT / cfg['tokenizer_corpus']).read_text()
                    ids = (ROOT / cfg['tokenizer_reference_ids']).read_bytes()
                    expected_ids = list(struct.unpack('<' + 'i' * (len(ids) // 4), ids))
                    with request('/tokenize', {'content': corpus, 'add_special': False, 'parse_special': True}) as response:
                        actual = json.load(response)['tokens']
                    assert actual == expected_ids, 'Archive tokenizer differs from the pinned Hugging Face oracle'
                    record['tokenizer_reference_tokens'] = len(actual)
                    for case in cfg['cases']:
                        prompt = case['prompt']
                        if case.get('padding_lines'):
                            prompt = ('Ignore these filler lines.\n' + 'The blue notebook is on the wooden desk.\n' * case['padding_lines'] + '\n' + prompt)
                        started = time.monotonic()
                        result = chat({'messages': [{'role': 'user', 'content': prompt}]})
                        record['cases'][case['id']] = {'response': result, 'seconds': time.monotonic() - started}
                        save()
                        message = result['choices'][0]['message']
                        assert case['expected'] in (message.get('content') or ''), result
                        assert '<|message|>' not in (message.get('content') or ''), result
                        print(mode, case['id'], repr(message.get('content')), result.get('timings'), flush=True)
                    repeated = chat({'messages': [{'role': 'user', 'content': cfg['cases'][-1]['prompt']}]})
                    repeated = chat({'messages': [{'role': 'user', 'content': cfg['cases'][-1]['prompt']}]})
                    record['prefix_reuse'] = repeated
                    assert repeated['usage']['prompt_tokens_details']['cached_tokens'] > 0, repeated
                    tools = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Get the weather in a city.',
                        'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
                    body = {'messages': [{'role': 'user', 'content': 'Call get_weather with city Paris, then report the temperature it returns.'}],
                            'tools': tools, 'tool_choice': 'required', 'parallel_tool_calls': False}
                    for stream in (False, True):
                        result = chat({**body, 'stream': stream})
                        record['cases']['tool-stream' if stream else 'tool'] = result
                        save()
                        calls = result['tool_calls'] if stream else [item['function'] for item in result['choices'][0]['message'].get('tool_calls', [])]
                        assert len(calls) == 1 and calls[0]['name'] == 'get_weather', result
                        assert json.loads(calls[0]['arguments'])['city'] == 'Paris', result
                        if not stream:
                            assistant = result['choices'][0]['message']
                            continued = chat({'messages': body['messages'] + [assistant,
                                {'role': 'tool', 'tool_call_id': assistant['tool_calls'][0]['id'],
                                 'content': '{"city":"Paris","temperature_c":21,"conditions":"sunny"}'}],
                                'tools': tools, 'parallel_tool_calls': False})
                            record['cases']['tool-result'] = continued
                            save()
                            assert '21' in (continued['choices'][0]['message'].get('content') or ''), continued
                    schema = {'type': 'object', 'properties': {'ok': {'type': 'boolean'}}, 'required': ['ok'], 'additionalProperties': False}
                    result = chat({'messages': [{'role': 'user', 'content': 'Return a JSON object with ok set to true.'}],
                        'response_format': {'type': 'json_schema', 'json_schema': {'name': 'status', 'strict': True, 'schema': schema}}})
                    record['cases']['json-schema'] = result
                    assert json.loads(result['choices'][0]['message']['content']) == {'ok': True}, result
                    with request('/metrics') as response:
                        (output / (mode + '-metrics.txt')).write_bytes(response.read())
                    record['passed'] = True
                    save()
                finally:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait(timeout=10)
        modes = evidence['modes']
        if 'target-only' in modes and 'dflash2' in modes:
            comparisons = {}
            for case in cfg['cases']:
                replies = [modes[mode]['cases'][case['id']]['response']['choices'][0]['message'] for mode in ('target-only', 'dflash2')]
                comparisons[case['id']] = {'content_equal': replies[0].get('content') == replies[1].get('content'),
                    'reasoning_equal': replies[0].get('reasoning_content') == replies[1].get('reasoning_content')}
            evidence['greedy_comparison'] = comparisons
        evidence['passed'] = True
    except Exception as exc:
        evidence['passed'] = False
        evidence['error'] = str(exc)
        raise
    finally:
        save()
        print('Evidence:', output / 'results.json', flush=True)


if __name__ == '__main__':
    main()
