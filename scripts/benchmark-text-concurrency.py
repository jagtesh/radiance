#!/usr/bin/env python3
"""Measure committed output throughput, per-stream decode and latency via SSE."""
import argparse
import concurrent.futures
import json
import hashlib
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request


TOPICS = ['database query planning', 'compiler diagnostics', 'distributed queue recovery',
          'network routing failures', 'filesystem integrity', 'parser error recovery',
          'test suite design', 'API documentation', 'memory allocation',
          'job scheduling fairness', 'log analysis', 'transaction isolation']


def payload(model, index, tokens, context_words, overhead_words):
    topic = TOPICS[index % len(TOPICS)]
    prompt = f'{topic}: request {index}. Explain practical diagnosis, design tradeoffs and worked examples in detail. Continue until the output limit.\n'
    if context_words:
        prompt += ' '.join(f'{topic.split()[0]}_{index}_{j}' for j in range(context_words))
    system = 'You are a software engineering agent. Explain your reasoning clearly and use concrete examples. This task requests an explanation only; no resource inspection is needed. '
    system += ' '.join(f'Operational guideline {j}: inspect evidence before changing configuration.' for j in range(overhead_words))
    tools = [{'type': 'function', 'function': {'name': f'inspect_resource_{j}',
              'description': f'Read diagnostic resource category {j}; returns structured observations without modifying files.',
              'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'},
              'limit': {'type': 'integer', 'minimum': 1}}, 'required': ['path']}}} for j in range(16)] if overhead_words else []
    body = {'model': model, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}], 'max_tokens': tokens,
            'ignore_eos': True, 'temperature': 0, 'seed': 123 + index, 'stream': True,
            'stream_options': {'include_usage': True}, 'cache_prompt': False}
    if tools:
        body.update(tools=tools, tool_choice='auto')
    return body


def request(base, model, index, tokens, barrier, context_words, overhead_words, stagger, parent_words, parent_delay):
    if index % 100 == 0 and parent_words:
        context_words = parent_words
    body = payload(model, index, tokens, context_words, overhead_words)
    req = urllib.request.Request(base + '/v1/chat/completions', data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer local'})
    barrier.wait()
    if index % 100 and stagger:
        time.sleep(stagger)
    if index % 100 == 0 and parent_delay:
        time.sleep(parent_delay)
    start = time.monotonic()
    first = last = None
    gaps = []
    usage = timings = None
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                if line.strip() == b'data: [DONE]':
                    break
                event = json.loads(line[6:])
                now = time.monotonic()
                if event.get('usage'):
                    usage = event['usage']
                if event.get('timings'):
                    timings = event['timings']
                if any(c.get('delta', {}).get('content') or c.get('delta', {}).get('reasoning_content') for c in event.get('choices', [])):
                    if first is None:
                        first = now
                    if last is not None:
                        gaps.append(now - last)
                    last = now
        elapsed = time.monotonic() - start
        count = usage['completion_tokens'] if usage else 0
        decode = timings.get('predicted_per_second') if timings else None
        if decode is None and first and last and last > first:
            decode = (count - 1) / (last - first)
        return {'request': index, 'prompt_sha256': hashlib.sha256(json.dumps(body['messages']).encode()).hexdigest(),
                'cached_tokens': usage.get('prompt_tokens_details', {}).get('cached_tokens') if usage else None,
                'started_monotonic': start, 'tokens': count, 'elapsed_seconds': elapsed,
                'ttft_seconds': first - start if first else None, 'decode_tps': decode,
                'max_chunk_gap_seconds': max(gaps, default=0), 'usage': usage, 'timings': timings}
    except Exception as exc:
        return {'request': index, 'error': str(exc), 'started_monotonic': start,
                'elapsed_seconds': time.monotonic() - start}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', default='http://127.0.0.1:8000')
    p.add_argument('--model', default='radiance-swift')
    p.add_argument('--levels', default='1,2,3,4')
    p.add_argument('--tokens', type=int, default=512)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--context-entries', '--context-words', dest='context_words', type=int, default=0,
                   help='Extra multi-token context entries; actual input token counts are recorded in usage')
    p.add_argument('--overhead-guidelines', type=int, default=0, help='System padding plus 16 real tool schemas')
    p.add_argument('--stagger-seconds', type=float, default=0, help='Delay all workers except the first')
    p.add_argument('--parent-context-entries', '--parent-context-words', dest='parent_context_words', type=int, default=0,
                   help='Extra multi-token user context entries for first worker')
    p.add_argument('--parent-delay-seconds', type=float, default=0)
    p.add_argument('--request-offset', type=int, default=0, help='Multiple of 100 selecting another deterministic task dataset')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.request_offset < 0 or a.request_offset % 100:
        p.error('--request-offset must be a nonnegative multiple of 100')
    output = {'model': a.model, 'url': a.url, 'tokens': a.tokens, 'context_entries': a.context_words,
              'overhead_guidelines': a.overhead_guidelines, 'stagger_seconds': a.stagger_seconds,
              'parent_context_entries': a.parent_context_words,
              'parent_delay_seconds': a.parent_delay_seconds,
              'request_offset': a.request_offset,
              'prompt_set': 'distinct-domains-v2', 'cache_prompt': False,
              'tool_choice': 'auto' if a.overhead_guidelines else None, 'runs': []}
    for level in map(int, a.levels.split(',')):
        for repeat in range(a.repeats):
            barrier = threading.Barrier(level)
            with concurrent.futures.ThreadPoolExecutor(max_workers=level) as pool:
                futures = [pool.submit(request, a.url, a.model, a.request_offset + repeat * 100 + i, a.tokens, barrier, a.context_words, a.overhead_guidelines, a.stagger_seconds, a.parent_context_words, a.parent_delay_seconds) for i in range(level)]
                rows = [f.result() for f in futures]
            success = [r for r in rows if 'error' not in r and r['tokens'] == a.tokens]
            rates = [r['decode_tps'] for r in success if r['decode_tps'] is not None]
            inputs = [r['usage']['prompt_tokens'] for r in success if r.get('usage')]
            elapsed = max(r.get('started_monotonic', 0) + r['elapsed_seconds'] for r in rows) - min(r.get('started_monotonic', 0) for r in rows)
            run = {'concurrency': level, 'repeat': repeat, 'requests': rows,
                   'zero_cache_verified': all(r.get('cached_tokens') == 0 for r in rows),
                   'input_tokens_min': min(inputs) if inputs else None,
                   'input_tokens_max': max(inputs) if inputs else None,
                   'aggregate_tps': sum(r['tokens'] for r in success) / elapsed,
                   'slowest_decode_tps': min(rates) if rates else None, 'all_completed': len(success) == level}
            output['runs'].append(run)
            a.output.parent.mkdir(parents=True, exist_ok=True)
            a.output.write_text(json.dumps(output, indent=2) + '\n')
            print(json.dumps({k:v for k,v in run.items() if k != 'requests'}), flush=True)


if __name__ == '__main__':
    main()
