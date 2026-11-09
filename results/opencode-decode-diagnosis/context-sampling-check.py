"""Resident DF16 diagnosis; do not publish prefixes or reserve checkpoint slots."""
import asyncio
import hashlib
import json
from pathlib import Path
import time

import aiohttp

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent/'context-sampling'
BASE = 'http://127.0.0.1:18518'


async def main():
    OUT.mkdir(exist_ok=True)
    spec = json.loads((ROOT/'tools/dflash/current-main-sampling.json').read_text())['prompts'][0]
    rows = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        async def get(path):
            async with session.get(BASE+path) as r:
                r.raise_for_status()
                return await r.json()

        async def post(path, body):
            async with session.post(BASE+path, json=body) as r:
                r.raise_for_status()
                return await r.json()

        initial = await get('/stats')
        info = await get('/server_info')
        assert info['engine']['speculation']['depth'] == 15
        assert initial['in_flight'] == 0
        (OUT/'initial-server-info.json').write_text(json.dumps(info, indent=2)+'\n')
        (OUT/'initial-stats.json').write_text(json.dumps(initial, indent=2)+'\n')

        def prompt(n):
            return ('<|im_start|>user\n'+spec['task']+'\n\nReference material:\n'+
                    (spec['context']+'\n')*n+'\n'+spec['instruction']+
                    '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')

        for target in (5000, 70000):
            trial = await post('/tokenize', {'content': prompt(1)})
            trial2 = await post('/tokenize', {'content': prompt(2)})
            increment = len(trial2['tokens'])-len(trial['tokens'])
            n = max(1, round((target-len(trial['tokens']))/increment)+1)
            text = prompt(n)
            actual = len((await post('/tokenize', {'content': text}))['tokens'])
            for temperature in (0, 1):
                before = await get('/stats')
                assert before['in_flight'] == 0, 'User request active; stop diagnostic'
                assert before['kv_tokens_total']-before['kv_tokens_used'] > actual+4096
                body = dict(prompt=text, n_predict=512, temperature=temperature, top_k=20,
                            top_p=0.95, seed=42, stream=True, cache_prompt=False)
                print(f'Start context={actual}, temperature={temperature}', flush=True)
                started = time.monotonic()
                final, chunks = {}, []
                async with session.post(BASE+'/completion', json=body) as r:
                    if r.status != 200:
                        raise RuntimeError(await r.text())
                    async for raw in r.content:
                        line = raw.decode().strip()
                        if not line.startswith('data: ') or line == 'data: [DONE]':
                            continue
                        event = json.loads(line[6:])
                        if 'error' in event:
                            raise RuntimeError(event['error'])
                        if event.get('content'):
                            chunks.append(event['content'])
                        if event.get('stop'):
                            final = event
                after = await get('/stats')
                t = final['timings']
                rounds = after['steps_decode']-before['steps_decode']
                row = dict(context_target=target, prompt_tokens=actual, temperature=temperature,
                    cache_prompt=False, prompt_sha256=hashlib.sha256(text.encode()).hexdigest(),
                    client_wall_s=time.monotonic()-started, timings=t,
                    round_ms=(after['step_ns_decode']-before['step_ns_decode'])/1e6/rounds,
                    decode_steps=rounds,
                    accepted_per_round=t['draft_n_accepted']/(t['draft_n']/15),
                    prefix_tokens_before=before['kv_tokens_cached'], prefix_tokens_after=after['kv_tokens_cached'],
                    checkpoints_written_delta=after['checkpoints_written']-before['checkpoints_written'],
                    prefix_evictions_delta=after['prefix_evictions']-before['prefix_evictions'],
                    mixed_steps_delta=after['steps_mixed']-before['steps_mixed'],
                    output_text=''.join(chunks))
                assert row['prefix_tokens_before'] == row['prefix_tokens_after']
                assert row['checkpoints_written_delta'] == row['prefix_evictions_delta'] == 0
                rows.append(row)
                (OUT/'results.json').write_text(json.dumps(rows, indent=2)+'\n')
                print(json.dumps({k:v for k,v in row.items() if k != 'output_text'}), flush=True)
        (OUT/'final-stats.json').write_text(json.dumps(await get('/stats'), indent=2)+'\n')


if __name__ == '__main__':
    asyncio.run(main())
