"""Quick real-router streaming concurrency check; leave services running."""
import asyncio
import json
import time
from pathlib import Path

import aiohttp
import yaml

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent


async def main():
    config = yaml.safe_load((ROOT / 'build/llama-swap/active.yaml').read_text())
    headers = {'Authorization': 'Bearer ' + config['apiKeys'][0]}
    async with aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=600)) as session:
        async def request(index, limit):
            body = {'model': 'radiance-swift', 'messages': [{'role': 'user', 'content':
                f'Write a long numbered list of practical tips about {index}. Give at least 100 detailed entries. Begin immediately.'}],
                'temperature': 0, 'max_tokens': limit, 'stream': True,
                'stream_options': {'include_usage': True}, 'reasoning_effort': 'none'}
            started = time.monotonic()
            events, chunks, usage, timings = [], [], {}, {}
            async with session.post('http://127.0.0.1:8000/v1/chat/completions', json=body) as response:
                if response.status != 200:
                    raise RuntimeError(f'{response.status}: {await response.text()}')
                async for raw in response.content:
                    line = raw.decode().strip()
                    if not line.startswith('data: ') or line == 'data: [DONE]':
                        continue
                    event = json.loads(line[6:])
                    if 'error' in event:
                        raise RuntimeError(event['error'])
                    usage = event.get('usage') or usage
                    timings = event.get('timings') or timings
                    for choice in event.get('choices', []):
                        delta = choice.get('delta', {})
                        value = delta.get('content') or delta.get('reasoning_content') or ''
                        if value:
                            events.append(time.monotonic())
                            chunks.append(value)
            if not events or not usage.get('completion_tokens'):
                raise RuntimeError('No generated content or usage')
            return dict(topic=index, started=started, first=events[0], last=events[-1],
                        finished=time.monotonic(), ttft_s=events[0]-started,
                        usage=usage, timings=timings, events=events, text=''.join(chunks))

        warmup = await request('gardening', 32)
        print('Warmup complete', flush=True)
        results = await asyncio.gather(*(request(topic, 512) for topic in
            ['bread baking', 'learning mathematics', 'maintaining bicycles', 'writing fiction']))
        common_start = max(r['first'] for r in results)
        common_end = min(r['last'] for r in results)
        for r in results:
            r['chunks_during_common_overlap'] = sum(common_start <= t <= common_end for t in r['events'])
        report = dict(timestamp_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                      warmup=warmup, requests=results, common_decode_overlap_s=common_end-common_start,
                      aggregate_completion_tokens_per_wall_s=sum(r['usage']['completion_tokens'] for r in results)/
                          (max(r['finished'] for r in results)-min(r['started'] for r in results)),
                      passed=common_end > common_start and all(r['chunks_during_common_overlap'] >= 2 for r in results))
        (OUT / 'receipt.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k not in ('warmup','requests')}, indent=2))
        for r in results:
            print(json.dumps({k:v for k,v in r.items() if k not in ('text','events')}, indent=2))
        assert report['passed'], 'Streams did not demonstrate concurrent output'


if __name__ == '__main__':
    asyncio.run(main())
