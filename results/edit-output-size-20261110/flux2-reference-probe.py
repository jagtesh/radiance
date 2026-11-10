"""Check Flux2's shared no-crop reference path with non-square inputs."""
import base64,io,json,time,urllib.request
from pathlib import Path
import yaml
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
images=[]
for index,size in enumerate(((320,160),(160,320))):
    image=Image.new('RGB',size,'white');draw=ImageDraw.Draw(image)
    draw.rectangle((0,0,size[0]-1,size[1]-1),outline='green',width=3)
    if index==0:draw.ellipse((120,40,200,120),fill='red')
    else:draw.rectangle((40,120,120,200),fill='blue')
    data=io.BytesIO();image.save(data,format='PNG');(OUT/f'wide-tall-reference-{index+1}.png').write_bytes(data.getvalue())
    images.append({'image_url':'data:image/png;base64,'+base64.b64encode(data.getvalue()).decode()})
cfg=yaml.safe_load((ROOT/'build/llama-swap/active.yaml').read_text())
body={'model':'flux2','prompt':'Place both the red circle from picture 1 and the blue square from picture 2 on a white background.',
      'images':images,'size':'768x512','steps':4,'seed':42}
start=time.monotonic()
request=urllib.request.Request('http://127.0.0.1:8000/v1/images/edits',data=json.dumps(body).encode(),
    headers={'Content-Type':'application/json','Authorization':'Bearer '+cfg['apiKeys'][0]})
with urllib.request.urlopen(request,timeout=600) as response:status=response.status;result=json.load(response)
data=base64.b64decode(result['data'][0].pop('b64_json'));actual=Image.open(io.BytesIO(data)).size
(OUT/'flux2-letterboxed-references.png').write_bytes(data)
receipt={'status':status,'model':'flux2','input_sizes':[[320,160],[160,320]],'requested_size':'768x512','actual_size':actual,
         'elapsed_seconds':time.monotonic()-start,'response':result}
(OUT/'flux2-reference-result.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt));assert actual==(768,512)
