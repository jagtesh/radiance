import urllib.request,json,pathlib,base64,time
root=pathlib.Path('runtime/krea-quality-investigation')
key=next(x.strip() for x in pathlib.Path('runtime/manager/api-keys').read_text().splitlines() if x.strip() and not x.startswith('#'))
prompt='A bright daytime editorial portrait of an adult woman wearing a blue cotton shirt, seated beside a large sunlit window in a white room, natural skin, clear eyes, soft shadows, accurate colors, clean detailed photograph.'
cases=[('base',{'lora_profile':'base'}),('default',{'lora_profile':'default'}),('identity_v2',{'lora_profile':'edit'}),('style_realism',{'loras':[{'name':'PornKrea2_epoch_10','strength':1.3},{'name':'realism_engine_krea2_v3.1','strength':0.8}]}),('base_balanced',{'lora_profile':'base','rebalance':'balanced'})]
cases += [('style_only', {'loras':[{'name':'PornKrea2_epoch_10','strength':1.3}]}), ('realism_only', {'loras':[{'name':'realism_engine_krea2_v3.1','strength':0.8}]}), ('style_identity', {'loras':[{'name':'PornKrea2_epoch_10','strength':1.3},{'name':'krea2_identity_edit_v2','strength':1.0}]}), ('realism_identity', {'loras':[{'name':'realism_engine_krea2_v3.1','strength':0.8},{'name':'krea2_identity_edit_v2','strength':1.0}]})]
cases += [('default_repeat',{'lora_profile':'default'}), ('default_reversed',{'loras':[{'name':'realism_engine_krea2_v3.1','strength':0.8},{'name':'krea2_identity_edit_v2','strength':1.0},{'name':'PornKrea2_epoch_10','strength':1.3}]}), ('base_after_stack',{'lora_profile':'base'})]
cases=[('exact_'+n,e) for n,e in cases if n in ['base','default','style_realism']]
for name,extra in cases:
 if (root/(name+'.png')).exists(): continue
 body=dict(model='krea2',prompt=prompt,seed=231564,width=768,height=768,steps=8,output_format='png',**extra)
 (root/(name+'.request.json')).write_text(json.dumps(body,indent=2))
 req=urllib.request.Request('http://127.0.0.1:8000/v1/images/generations',json.dumps(body).encode(),{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
 t=time.time()
 try:
  with urllib.request.urlopen(req,timeout=600) as r: result=json.load(r)
  for i,item in enumerate(result.get('data',[])):
   if 'b64_json' in item: (root/(name+'.png')).write_bytes(base64.b64decode(item.pop('b64_json')))
  result['elapsed_s']=time.time()-t
  (root/(name+'.response.json')).write_text(json.dumps(result,indent=2)); print(name,round(time.time()-t,2),flush=True)
 except Exception as e:
  detail=e.read().decode() if hasattr(e,'read') else str(e)
  (root/(name+'.error.txt')).write_text(detail); print(name,detail,flush=True)
