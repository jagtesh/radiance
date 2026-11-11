import os,sys,pathlib,json,time,threading,re
sys.path[:0]=['/opt/radiance','/code/ComfyUI']
out=pathlib.Path('/opt/radiance/results/native-image-migration-20261110/prior-kroma-comparison');out.mkdir(exist_ok=True)
profile=json.load(open('/opt/radiance/deploy/llama-swap/profiles/pytorch-kroma-031.json'));worker=profile['worker']
os.environ.update(worker.get('environment',{}))
# Preserve the deployed ctypes ABI without replacing the new shared build artifact.
from experiments.krea2_mxfp4 import probe_r9700
Original=probe_r9700.R9700MXFP4
probe_r9700.R9700MXFP4=lambda path:Original('/tmp/radiance-pre-esrgan-build/libr4d.so')
from inference_service.models.krea2 import Krea2
import torch
baseline=int(pathlib.Path('/sys/class/drm/card5/device/mem_info_vram_used').read_text())
start=time.perf_counter();engine=Krea2(worker,model='kroma_v031_turbo_quark_mxfp4.safetensors',vae=None)
print('MODEL_READY',time.perf_counter()-start,flush=True)
receipt={'profile':profile,'kernel_backup':'/tmp/radiance-pre-esrgan-build/libr4d.so','scope':'Original local model loader/conditioning/sampling, native remote text; VAE deliberately excluded because it is remote and legacy config invokes SSH Python','baseline_device_used_bytes':baseline,'runs':[]}
prompt='A red ceramic teapot on a wooden kitchen table, soft window light, photograph'
for i in range(3):
 torch.cuda.reset_peak_memory_stats();peak=[0];stop=threading.Event();counts={}
 def sample():
  while not stop.is_set():
   peak[0]=max(peak[0],int(pathlib.Path('/sys/class/drm/card5/device/mem_info_vram_used').read_text()))
   stop.wait(.02)
 thread=threading.Thread(target=sample);thread.start()
 try:
  with torch.inference_mode():
   t=time.perf_counter();positive=engine.encode(prompt,port=8201);negative=engine.zero_conditioning(positive);conditioning=time.perf_counter()-t
   latent=engine.sd3_latent(512,512);torch.cuda.synchronize();t=time.perf_counter()
   result=engine.sample(latent,positive,negative,seed=43,steps=8,cfg=1,sampler='euler',scheduler='simple',denoise=1)
   torch.cuda.synchronize();sampling=time.perf_counter()-t
 finally:stop.set();thread.join()
 fds={}
 for f in pathlib.Path('/proc/self/fdinfo').glob('*'):
  try:
   text=f.read_text()
   if 'drm-client-id:' not in text:continue
   data=dict(line.split(':',1) for line in text.splitlines() if ':' in line)
   if data.get('drm-pdev','').strip()!='0000:03:00.0':continue
   fds[data['drm-client-id'].strip()]={k:v.strip() for k,v in data.items() if k.startswith('drm-')}
  except OSError:pass
 row={'run':i,'conditioning_seconds':conditioning,'sampling_seconds':sampling,'peak_device_used_bytes':peak[0],'torch_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'torch_peak_reserved_bytes':torch.cuda.max_memory_reserved(),'postrun_drm_clients':fds,'latent_shape':list(result['samples'].shape)}
 receipt['runs'].append(row);(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('RESULT '+json.dumps(row),flush=True)
print('COMPLETE',flush=True)
