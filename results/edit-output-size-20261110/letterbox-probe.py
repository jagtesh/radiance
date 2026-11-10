"""Check actual tensor padding and content geometry, rather than mocking transforms."""
import base64,io,json,sys
from pathlib import Path
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),'/code/ComfyUI']
from inference_service.torch_runtime import image_tensor,fit_reference_tensor

source=Image.new('RGB',(173,91),'white');buffer=io.BytesIO();source.save(buffer,format='PNG')
encoded=base64.b64encode(buffer.getvalue()).decode()
rows=[]
for name,pixels in [('requested-landscape',image_tensor(encoded,canvas_size=(768,512))),
                    ('requested-portrait',image_tensor(encoded,canvas_size=(512,768))),
                    ('qwen-grid',fit_reference_tensor(image_tensor(encoded),512,32,method='lanczos')),
                    ('firered-grid',fit_reference_tensor(image_tensor(encoded),1024,16)),
                    ('firered-vision',fit_reference_tensor(image_tensor(encoded),384,1))]:
    active=(pixels[0].amax(dim=-1)>0.5).nonzero()
    top,left=active.min(dim=0).values.tolist();bottom,right=active.max(dim=0).values.tolist()
    width,height=right-left+1,bottom-top+1
    # Integer resizing rounds by at most one pixel; the target aspect must never
    # stretch the white reference to fill the black padded canvas.
    assert abs(width-height*173/91)<=2,(name,width,height)
    black=(pixels[0]==0).all(dim=-1)
    assert black.any(),name
    rows.append({'case':name,'canvas_wh':[pixels.shape[2],pixels.shape[1]],'content_wh':[width,height],
                 'padding_rgb':pixels[0][black][0].tolist()})
Path(__file__).with_name('letterbox-results.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows))
