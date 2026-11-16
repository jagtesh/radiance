import urllib.request,json,pathlib,base64,time,datetime
r=pathlib.Path('runtime/krea-realism-sweep')
key=next(x.strip() for x in pathlib.Path('runtime/manager/api-keys').read_text().splitlines() if x.strip() and not x.startswith('#'))
prompts={
 'window_portrait':'A bright daytime editorial portrait of an adult woman wearing a blue cotton shirt, seated beside a large sunlit window in a white room, natural skin, clear eyes, soft shadows, accurate colors, clean detailed photograph.',
 'garden_portrait':'A daytime editorial photograph of an adult woman wearing a cream linen shirt, seated at a wooden table in a green garden, soft natural daylight, natural skin, clear eyes, accurate colors, clean detailed photograph.'}
seeds=[231564,71903,420817,902651]
manifest={'prompts':prompts,'seeds':seeds,'strengths':[0.8,0.3,0.0],'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'ordering':'strength then prompt then seed; every planned condition once; failures not retried'}
(r/'manifest.json').write_text(json.dumps(manifest,indent=2));results=[]
for strength in [0.8,0.3,0.0]:
 for name,prompt in prompts.items():
  for seed in seeds:
   tag=f'{name}_s{seed}_r{strength}'
   body=dict(model='krea2',prompt=prompt,seed=seed,width=768,height=768,steps=8,rebalance=False,output_format='png',loras=[{'name':'PornKrea2_epoch_10','strength':1.3},{'name':'krea2_identity_edit_v2','strength':1.0},{'name':'realism_engine_krea2_v3.1','strength':strength}] if strength else [{'name':'PornKrea2_epoch_10','strength':1.3},{'name':'krea2_identity_edit_v2','strength':1.0}])
   (r/(tag+'.request.json')).write_text(json.dumps(body,indent=2));t=time.time();row={'tag':tag,'prompt_id':name,'seed':seed,'strength':strength,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
   try:
    q=urllib.request.Request('http://127.0.0.1:8000/v1/images/generations',json.dumps(body).encode(),{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    with urllib.request.urlopen(q,timeout=600) as response: result=json.load(response)
    assert len(result.get('data',[]))==1,'expected one image'
    img=result['data'][0].pop('b64_json');(r/(tag+'.png')).write_bytes(base64.b64decode(img));row['status']='ok';row['elapsed_s']=time.time()-t
    (r/(tag+'.response.json')).write_text(json.dumps(result,indent=2))
   except Exception as e:
    row['status']='failed';row['error']=e.read().decode() if hasattr(e,'read') else str(e);row['elapsed_s']=time.time()-t
   results.append(row);(r/'runs.json').write_text(json.dumps(results,indent=2));print(tag,row['status'],round(row['elapsed_s'],2),flush=True)
