import asyncio,json,time,yaml
from pathlib import Path
import aiohttp
ROOT=Path(__file__).resolve().parents[2];BASE='http://127.0.0.1:8000'
async def main():
 cfg=yaml.safe_load((ROOT/'build/llama-swap/active.yaml').read_text())
 headers={'Authorization':'Bearer '+cfg['apiKeys'][0]}
 async with aiohttp.ClientSession(headers=headers,timeout=aiohttp.ClientTimeout(total=180)) as client:
  async with client.get(BASE+'/running') as response:
   running=(await response.json())['running']
  native=next(row['proxy'] for row in running if row['model']=='radiance-swift')
  native=native.replace('localhost','127.0.0.1')
  async def memory():
   async with client.get(native+'/admin/memory') as r:return await r.json()
  before=await memory()
  first={'model':'radiance-swift','messages':[{'role':'user','content':'Count from 1 to 100000, one number per line. Continue counting.'}],
         'max_tokens':120000,'ignore_eos':True,'stream':True,'temperature':0,'chat_template_kwargs':{'enable_thinking':False}}
  start=time.monotonic()
  stream=await client.post(BASE+'/v1/chat/completions',json=first)
  assert stream.status==200,await stream.text()
  first_chunk=await stream.content.readline()
  held=await memory()
  second={'model':'radiance-swift','messages':[{'role':'user','content':'Reply exactly WAIT_OK.'}],
          'temperature':0,'chat_template_kwargs':{'enable_thinking':False}}
  async def send_second():
   async with client.post(BASE+'/v1/chat/completions',json=second) as r:return {'status':r.status,'body':await r.json()}
  queued=asyncio.create_task(send_second())
  try:
   await asyncio.sleep(2)
   parked=not queued.done();during=await memory()
   assert parked,'request should wait while the first request holds output capacity'
  finally:stream.close()
  reply=await asyncio.wait_for(queued,60)
  after=await memory()
  result={'first_status':200,'first_stream_received':bool(first_chunk),'second_omitted_max_tokens':True,
          'second_parked_for_seconds':2,'parked':parked,'second':reply,'elapsed_seconds':time.monotonic()-start,
          'before':before,'first_reservation':held,'while_parked':during,'after':after}
  (ROOT/'results/api-references-waiting-20261110/live-kv-parking.json').write_text(json.dumps(result,indent=2)+'\n')
  assert reply['status']==200,reply
  assert after['reserved_tokens']==0,after
  print(json.dumps({'parked':parked,'second_status':reply['status'],'reply':reply['body']['choices'][0]['message'],
                    'first_reserved':held['reserved_tokens'],'while_parked_reserved':during['reserved_tokens'],
                    'after_reserved':after['reserved_tokens']}))
asyncio.run(main())
