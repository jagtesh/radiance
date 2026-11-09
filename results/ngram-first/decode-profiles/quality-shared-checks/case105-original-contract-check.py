import asyncio,pathlib,types,json,inspect
root=pathlib.Path(__file__).resolve().parent.parent / 'quality-input'
def load(label):
 s=(root/f'case105-{label}.txt').read_text().split('```python\n',1)[1].split('```',1)[0].split('import pytest',1)[0]
 m=types.ModuleType('case105_'+label);import sys;sys.modules[m.__name__]=m;exec(s,m.__dict__);return m
async def tick():
 f=asyncio.get_running_loop().create_future();asyncio.get_running_loop().call_soon(f.set_result,None);await f
async def checks(m):
 out={}
 c=m.AsyncBoundedCache(4,1,clock=lambda:0,**({'default_ttl':10} if 'default_ttl' in inspect.signature(m.AsyncBoundedCache).parameters else {'ttl':10})); gate=asyncio.Event();started=asyncio.Event();active=0;peak=0
 async def loader(k):
  nonlocal active,peak
  active+=1;peak=max(peak,active)
  if k=='a':started.set()
  try:await gate.wait();return k
  finally:active-=1
 t=asyncio.create_task(c.get('a',loader));await started.wait()
 attached=asyncio.Event()
 async def join():attached.set();return await c.get('a',loader)
 j=asyncio.create_task(join());await attached.wait();t.cancel();await asyncio.gather(t,return_exceptions=True)
 b=asyncio.create_task(c.get('b',loader));await tick();out['peak_loaders_after_one_of_two_a_waiters_cancelled']=peak
 gate.set();await asyncio.gather(j,b);await c.close()
 # Closed before an owned loader's first execution.
 c=m.AsyncBoundedCache(4,1,clock=lambda:0,**({'default_ttl':10} if 'default_ttl' in inspect.signature(m.AsyncBoundedCache).parameters else {'ttl':10}))
 async def instant(k):return k
 t=asyncio.create_task(c.get('a',instant));cl=asyncio.create_task(c.close());await cl;await tick()
 out['prestart_close_caller_done']=t.done()
 if not t.done():t.cancel()
 await asyncio.gather(t,return_exceptions=True)
 # Same-key callers queued behind an unrelated load.
 c=m.AsyncBoundedCache(4,1,clock=lambda:0,**({'default_ttl':10} if 'default_ttl' in inspect.signature(m.AsyncBoundedCache).parameters else {'ttl':10}));gate=asyncio.Event();started=asyncio.Event();calls=[]
 async def queuedloader(k):
  calls.append(k)
  if k=='block':started.set();await gate.wait()
  return k
 blocker=asyncio.create_task(c.get('block',queuedloader));await started.wait()
 q1=asyncio.create_task(c.get('x',queuedloader));q2=asyncio.create_task(c.get('x',queuedloader));await tick();gate.set()
 await asyncio.gather(blocker,q1,q2);out['calls_for_queued_same_key']=calls.count('x');await c.close()
 return out
async def main():
 for label in 'AB':print(label,json.dumps(await checks(load(label))))
asyncio.run(main())
