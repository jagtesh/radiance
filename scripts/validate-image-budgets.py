#!/usr/bin/env python3
"""Exercise live router reservations/profile transitions and save measured receipts."""
import argparse
import base64
import io
import json
from pathlib import Path
import runpy
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference_service.dynamic_budget import descendants
from inference_service.gpu_budget import resident_client_memory
multipart = runpy.run_path(str(ROOT/'scripts/smoke-llama-swap.py'))['multipart']


def call(path, body=None):
    request = urllib.request.Request('http://127.0.0.1:8000'+path,
        data=None if body is None else json.dumps(body).encode(),
        headers={'Authorization':'Bearer local','Content-Type':'application/json'})
    with urllib.request.urlopen(request, timeout=1200) as response:
        data = response.read()
        try:
            return json.loads(data)
        except ValueError:
            return data.decode()


def leases():
    try:
        return json.loads((ROOT/'build/llama-swap/gpu-budget/leases.json').read_text())
    except (OSError, ValueError):
        return []


def memory():
    try:
        return json.load(urllib.request.urlopen('http://127.0.0.1:18518/admin/memory',timeout=5))
    except OSError:
        return None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--models',default='kreation,krea2-edit,moss,qwen-image,qwen-edit')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from PIL import Image, ImageDraw
    scenarios={
      'kreation': [('base','512x512',8),('darkbrush','512x512',8),('default','512x512',8),('skye','1024x1024',8),('base','512x512',8)],
      'krea2-edit':[('base','512x512',10),('default','840x1256',10),('darkbrush','512x512',10),('base','512x512',10)],
      'moss':[(None,'1024x1024',30),(None,'1536x1536',30),(None,'512x512',8)],
      'qwen-image':[(None,'512x512',25),(None,'1024x1024',25),(None,'1536x1536',25),(None,'512x512',8)],
      'qwen-edit':[(None,'512x512',25),(None,'1024x512',25)]}
    results=[];samples=[];stop=threading.Event()
    def sample():
        while not stop.is_set():
            try:
                image_leases=[x for x in leases() if x['kind']=='image']
                owners=set()
                for lease in image_leases:owners.update(descendants(lease['pid']))
                samples.append({'monotonic':time.monotonic(),'private_bytes':resident_client_memory('0000:03:00.0',pids=owners),
                                'leases':[{k:l.get(k) for k in ['model','peak_mib','budget']} for l in image_leases]})
            except OSError:pass
            stop.wait(.01)
    thread=threading.Thread(target=sample);thread.start()
    try:
        for model in a.models.split(','):
            for i,(profile,size,steps) in enumerate(scenarios[model]):
                before=memory();start=time.monotonic();width,height=map(int,size.split('x'))
                body={'model':model,'prompt':'A blue ceramic cup on a wooden table beside a green plant, soft window light.','steps':steps,'seed':100+i}
                if profile:body['lora_profile']=profile
                edit=model in ['krea2-edit','qwen-edit'];headers={'Authorization':'Bearer local'}
                if model!='qwen-edit':body['size']=size
                if edit:
                    image=Image.new('RGB',(width,height),'#d0c8ac');draw=ImageDraw.Draw(image)
                    draw.rectangle((width//3,height//3,2*width//3,2*height//3),fill='#2859ad')
                    path=a.output/f'{model}-input-{size}.png';image.save(path)
                    payload,headers['Content-Type']=multipart(body,path)
                else:payload=json.dumps(body).encode();headers['Content-Type']='application/json'
                row={'model':model,'lora_profile':profile,'size':size,'steps':steps,'memory_before':before,
                     'started_monotonic':start,'peak_scope':'entire transition, including retained previous worker until reaped'}
                try:
                    request=urllib.request.Request('http://127.0.0.1:8000'+('/v1/images/edits' if edit else '/v1/images/generations'),data=payload,headers=headers)
                    result=json.load(urllib.request.urlopen(request,timeout=1200))
                    data=base64.b64decode(result['data'][0]['b64_json']);image=Image.open(io.BytesIO(data));image.load()
                    row.update(ok=True,output_dimensions=list(image.size))
                    (a.output/f'{model}-{i}-{profile or "none"}-{size}.png').write_bytes(data)
                except urllib.error.HTTPError as exc:row.update(ok=False,status=exc.code,error=exc.read().decode())
                except Exception as exc:row.update(ok=False,error=str(exc))
                row['elapsed_seconds']=time.monotonic()-start
                row['sampled_private_peak_bytes']=max((x['private_bytes'] for x in samples if x['monotonic']>=start),default=0)
                row['sampled_transition_private_peak_bytes']=row['sampled_private_peak_bytes']
                row['maximum_reservation_mib_during_request']=max((sum(l['peak_mib'] for l in x['leases']) for x in samples if x['monotonic']>=start),default=0)
                row['leases_after']=leases();row['memory_after']=memory()
                for lease in row['leases_after']:
                    if lease['kind']=='image' and lease['model']==model:
                        row['worker_health_after']=json.load(urllib.request.urlopen(f"http://127.0.0.1:{lease['port']}/health"))
                results.append(row)
                (a.output/'results.json').write_text(json.dumps({'results':results},indent=2)+'\n')
                print(model,profile,size,row['ok'],round(row['sampled_private_peak_bytes']/1024**3,3),row.get('error',''),flush=True)
                if not row['ok']:break
            call('/api/models/unload/'+model,{})
            time.sleep(.25)
            (a.output/f'{model}-release.json').write_text(json.dumps({'leases':leases(),'memory':memory()},indent=2)+'\n')
    finally:
        stop.set();thread.join()
        (a.output/'samples.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in samples))


if __name__=='__main__':main()
