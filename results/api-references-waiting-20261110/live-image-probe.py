"""Exercise real reference-image routes; read credentials locally, never record them."""
import asyncio,base64,io,json,time
from pathlib import Path
import aiohttp,yaml
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent

async def main():
    cfg=yaml.safe_load((ROOT/'build/llama-swap/active.yaml').read_text())
    pictures=[]
    for index in range(3):
        image=Image.new('RGB',(256,256),'white');draw=ImageDraw.Draw(image)
        if index==0:draw.ellipse((48,48,208,208),fill='red')
        elif index==1:draw.rectangle((48,48,208,208),fill='blue')
        else:draw.polygon([(128,40),(40,216),(216,216)],fill='green')
        buffer=io.BytesIO();image.save(buffer,format='PNG');pictures.append(buffer.getvalue())
        (OUT/f'reference-{index+1}.png').write_bytes(pictures[-1])
    results=[]
    async with aiohttp.ClientSession(headers={'Authorization':'Bearer '+cfg['apiKeys'][0]},
            timeout=aiohttp.ClientTimeout(total=600)) as client:
        for model,count,kind in [('qwen-edit',2,'json-images[]'),('qwen-edit',2,'multipart-images[]'),
                                 ('firered-edit',3,'json-images'),('flux2',2,'multipart-image[]')]:
            prompt='Combine the subjects from all reference images on one white canvas. Preserve each shape and its color.'
            fields={'model':model,'prompt':prompt,'seed':42,'steps':4 if model=='flux2' else 1}
            if model=='flux2':fields['size']='512x512'
            if kind.startswith('json'):
                key=kind.removeprefix('json-')
                fields[key]=[{'image_url':'data:image/png;base64,'+base64.b64encode(x).decode()} for x in pictures[:count]]
                args={'json':fields}
            else:
                form=aiohttp.FormData()
                for key,value in fields.items():form.add_field(key,str(value))
                for data in pictures[:count]:form.add_field(kind.removeprefix('multipart-'),data,filename='reference.png',content_type='image/png')
                args={'data':form}
            print('Starting',model,kind,flush=True);start=time.monotonic()
            try:
                async with client.post('http://127.0.0.1:8000/v1/images/edits',**args) as response:
                    body=await response.json();status=response.status
                result={'model':model,'references':count,'format':kind,'status':status,'elapsed_seconds':time.monotonic()-start}
                if status==200:
                    data=base64.b64decode(body['data'][0].pop('b64_json'))
                    name=f'{model}-{kind}.png';(OUT/name).write_bytes(data)
                    result.update(response=body,artifact=name,image_size=Image.open(io.BytesIO(data)).size)
                else:result['error']=body
            except Exception as exc:result={'model':model,'format':kind,'error':str(exc),'exception':type(exc).__name__}
            results.append(result);(OUT/'live-image-edits.json').write_text(json.dumps(results,indent=2)+'\n')
            print(json.dumps(result),flush=True)
    if any(x.get('status')!=200 for x in results):raise SystemExit(1)

if __name__=='__main__':asyncio.run(main())
