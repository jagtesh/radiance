"""Probe exact output geometry through the public edit API with two references."""
import argparse,asyncio,base64,io,json,time
from pathlib import Path
import aiohttp,yaml
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
REFS=ROOT/'results/api-references-waiting-20261110'

async def main(only=None):
    cfg=yaml.safe_load((ROOT/'build/llama-swap/active.yaml').read_text())
    images=[{'image_url':'data:image/png;base64,'+base64.b64encode((REFS/f'reference-{i}.png').read_bytes()).decode()} for i in (1,2)]
    results=json.loads((OUT/'live-results.json').read_text()) if only and (OUT/'live-results.json').exists() else []
    if only: results=[row for row in results if row['model']!=only]
    async with aiohttp.ClientSession(headers={'Authorization':'Bearer '+cfg['apiKeys'][0]},timeout=aiohttp.ClientTimeout(total=600)) as client:
        async def capture(model):
            with (OUT/(model+'-worker.log')).open('w') as log:
                try:
                    async with client.get('http://127.0.0.1:8000/logs/stream/'+model,timeout=aiohttp.ClientTimeout(total=None)) as response:
                        async for chunk in response.content.iter_any():
                            log.write(chunk.decode(errors='replace'));log.flush()
                except asyncio.CancelledError: pass
        logs=[asyncio.create_task(capture(model)) for model in ('qwen-edit','firered-edit')]
        for model in ((only,) if only else ('qwen-edit','firered-edit')):
            for size in ('768x512','512x768'):
                fields={'model':model,'prompt':'Place the red circle and blue square from the reference images together on a white background. Both should be visible.',
                        'images':images,'size':size,'steps':1,'seed':42}
                start=time.monotonic();print('Starting',model,size,flush=True)
                async with client.post('http://127.0.0.1:8000/v1/images/edits',json=fields) as response:
                    status=response.status;body=await response.json()
                row={'model':model,'requested_size':size,'references':2,'status':status,'elapsed_seconds':time.monotonic()-start}
                if status==200:
                    data=base64.b64decode(body['data'][0].pop('b64_json'));actual=Image.open(io.BytesIO(data)).size
                    artifact=f'{model}-{size}.png';(OUT/artifact).write_bytes(data)
                    row.update(actual_size=actual,artifact=artifact,response=body)
                else:row['error']=body
                results.append(row);(OUT/'live-results.json').write_text(json.dumps(results,indent=2)+'\n')
                print(json.dumps(row),flush=True)
                assert status==200,row
                assert tuple(map(int,size.split('x')))==actual,row
        for task in logs: task.cancel()
        await asyncio.gather(*logs,return_exceptions=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=('qwen-edit','firered-edit'))
    asyncio.run(main(parser.parse_args().model))
