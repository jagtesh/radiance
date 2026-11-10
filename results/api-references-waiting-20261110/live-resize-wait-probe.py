"""Verify waiting across a context resize, then restore the original policy."""
import asyncio,json,time
from pathlib import Path
import aiohttp,yaml

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
BASE='http://127.0.0.1:8000'

async def main():
 cfg=yaml.safe_load((ROOT/'build/llama-swap/active.yaml').read_text())
 async with aiohttp.ClientSession(headers={'Authorization':'Bearer '+cfg['apiKeys'][0]},timeout=aiohttp.ClientTimeout(total=180)) as client:
  async with client.get(BASE+'/running') as response:running=(await response.json())['running']
  native=next(x['proxy'] for x in running if x['model']=='radiance-swift').replace('localhost','127.0.0.1')
  async def control(body=None):
   async with client.request('GET' if body is None else 'POST',native+'/admin/memory',json=body) as response:
    return response.status,await response.json()
  _,before=await control();stream=None;queued=None
  result={'before':before}
  try:
   stream=await client.post(BASE+'/v1/chat/completions',json={'model':'radiance-swift','messages':[{'role':'user','content':'Count from 1 to 100000, one number per line, continue counting.'}],
     'max_tokens':120000,'ignore_eos':True,'stream':True,'temperature':0,'chat_template_kwargs':{'enable_thinking':False}})
   assert stream.status==200,await stream.text()
   await stream.content.readline()
   status,draining=await control({'max_context_tokens':1024,'drain':True})
   assert status==409 and draining['draining'],draining
   result['draining']=draining
   async def second():
    async with client.post(BASE+'/v1/chat/completions',json={'model':'radiance-swift','messages':[{'role':'user','content':'Reply exactly RESIZE_OK.'}],
      'temperature':0,'chat_template_kwargs':{'enable_thinking':False}}) as response:
     return {'status':response.status,'body':await response.json()}
   queued=asyncio.create_task(second());await asyncio.sleep(1)
   assert not queued.done(),'request did not stay parked during the drain'
   result['parked_during_drain']=True
   stream.close();stream=None
   deadline=time.monotonic()+10
   while (await control())[1]['reserved_tokens']:
    assert time.monotonic()<deadline,'canceled stream retained reservation'
    await asyncio.sleep(.05)
   status,shrunk=await control({'max_context_tokens':1024,'drain':False})
   assert status==200,shrunk
   result['resized']=shrunk
   result['second']=await asyncio.wait_for(queued,30)
   assert result['second']['status']==200,result['second']
  finally:
   if stream is not None:stream.close()
   if queued is not None and not queued.done():queued.cancel();await asyncio.gather(queued,return_exceptions=True)
   status,restored=await control({'max_context_tokens':before['context_limit'],'drain':False})
   result['restored']=restored
   (OUT/'live-resize-wait.json').write_text(json.dumps(result,indent=2)+'\n')
   assert status==200 and restored['context_limit']==before['context_limit'],restored
  print(json.dumps({'parked':result['parked_during_drain'],'second_status':result['second']['status'],
                    'response':result['second']['body']['choices'][0]['message'],
                    'restored_context':result['restored']['context_limit'],'reserved_after':result['restored']['reserved_tokens']}))

if __name__=='__main__':asyncio.run(main())
