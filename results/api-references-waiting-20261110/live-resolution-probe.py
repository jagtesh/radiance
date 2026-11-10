"""Check that a non-square requested Flux2 edit size reaches the actual output."""
import base64,io,json,time,urllib.request
from pathlib import Path
import yaml
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
cfg=yaml.safe_load((ROOT/'build/llama-swap/active.yaml').read_text())
body={'model':'flux2','prompt':'Place the red circle from picture 1 and blue square from picture 2 side by side, both visible, on white.',
      'size':'768x512','steps':4,'seed':42,'images':[{'image_url':'data:image/png;base64,'+
      base64.b64encode((OUT/f'reference-{i}.png').read_bytes()).decode()} for i in (1,2)]}
start=time.monotonic()
request=urllib.request.Request('http://127.0.0.1:8000/v1/images/edits',data=json.dumps(body).encode(),
                              headers={'Content-Type':'application/json','Authorization':'Bearer '+cfg['apiKeys'][0]})
with urllib.request.urlopen(request,timeout=600) as response:
    status=response.status;result=json.load(response)
data=base64.b64decode(result['data'][0].pop('b64_json'))
size=Image.open(io.BytesIO(data)).size
(OUT/'flux2-768x512.png').write_bytes(data)
receipt={'model':'flux2','references':2,'format':'json-images','requested_size':body['size'],'actual_size':size,
         'status':status,'elapsed_seconds':time.monotonic()-start,'response':result,'artifact':'flux2-768x512.png'}
(OUT/'live-resolution.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
assert size==(768,512),size
