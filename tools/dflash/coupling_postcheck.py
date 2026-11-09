"""Tool and continuation API checks after an isolated coupling timing run."""
import json
from pathlib import Path
import sys
import urllib.request

base, dest = sys.argv[1:]
results = []


def post(body):
    req = urllib.request.Request(base+'/v1/chat/completions', data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


for temperature in (0, 1):
    body = {'model': 'radiance-swift', 'messages': [{'role': 'user', 'content':
        'Call report_status with status READY and count 3.'}], 'max_tokens': 128,
        'temperature': temperature, 'seed': 42, 'reasoning_effort': 'none',
        'tools': [{'type': 'function', 'function': {'name': 'report_status', 'strict': True,
            'parameters': {'type': 'object', 'properties': {
                'status': {'type': 'string', 'enum': ['READY']},
                'count': {'type': 'integer', 'enum': [3]}},
                'required': ['status', 'count'], 'additionalProperties': False}}}],
        'tool_choice': {'type': 'function', 'function': {'name': 'report_status'}}}
    response = post(body)
    calls = response['choices'][0]['message'].get('tool_calls', [])
    passed = len(calls) == 1 and calls[0]['function']['name'] == 'report_status'
    if passed:
        passed = json.loads(calls[0]['function']['arguments']) == {'status': 'READY', 'count': 3}
    results.append({'check': 'strict-forced-tool', 'temperature': temperature,
                    'passed': passed, 'response': response})
response = post({'model': 'radiance-swift', 'messages': [
    {'role': 'user', 'content': 'Remember the word READY.'},
    {'role': 'assistant', 'content': 'READY'},
    {'role': 'user', 'content': 'Repeat that word and nothing else.'}],
    'max_tokens': 32, 'temperature': 1, 'seed': 42, 'reasoning_effort': 'none'})
results.append({'check': 'conversation-continuation',
                'passed': 'READY' in (response['choices'][0]['message'].get('content') or ''),
                'response': response})
Path(dest).write_text(json.dumps(results, indent=2)+'\n')
assert all(r['passed'] for r in results), 'API postcheck failed; see receipt'
print('Three tool/continuation API checks passed', flush=True)
