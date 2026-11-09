import asyncio,pathlib,sys,types
root=pathlib.Path(__file__).resolve().parent.parent/'quality-input'
code=(root/'case105-A.txt').read_text().split('```python\n',1)[1].split('```',1)[0].split('import pytest',1)[0]
m=types.ModuleType('case105_A_replacement');sys.modules[m.__name__]=m;exec(code,m.__dict__)
async def tick():
 f=asyncio.get_running_loop().create_future();asyncio.get_running_loop().call_soon(f.set_result,None);await f
async def main():
 c=m.AsyncBoundedCache(4,1,clock=lambda:0,default_ttl=10)
 started=asyncio.Event();cancel_cleanup=asyncio.Event();release_cleanup=asyncio.Event()
 async def old(k):
  started.set()
  try:await asyncio.Event().wait()
  except asyncio.CancelledError:
   cancel_cleanup.set();await release_cleanup.wait();raise
 async def replacement(k):return 'replacement-result'
 t=asyncio.create_task(c.get('x',old));await started.wait();t.cancel();await cancel_cleanup.wait()
 q=asyncio.create_task(c.get('x',replacement));await tick();release_cleanup.set()
 results=await asyncio.gather(t,q,return_exceptions=True)
 print('A cancelled-old-load / replacement outcomes:',[type(r).__name__ if isinstance(r,BaseException) else r for r in results])
 await c.close()
asyncio.run(main())
