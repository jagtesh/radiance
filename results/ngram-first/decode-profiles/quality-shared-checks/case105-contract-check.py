import asyncio,inspect,json,pathlib,sys,types
root=pathlib.Path(__file__).resolve().parent.parent/'quality-input'
def load(label):
 code=(root/f'case105-{label}.txt').read_text().split('```python\n',1)[1].split('```',1)[0].split('import pytest',1)[0]
 m=types.ModuleType('case105_'+label);sys.modules[m.__name__]=m;exec(code,m.__dict__);return m
async def tick():
 f=asyncio.get_running_loop().create_future();asyncio.get_running_loop().call_soon(f.set_result,None);await f
async def checks(m):
 def cache():
  kw={'clock':lambda:0,'default_ttl' if 'default_ttl' in inspect.signature(m.AsyncBoundedCache).parameters else 'ttl':10}
  return m.AsyncBoundedCache(4,1,**kw)
 out={};c=cache();start=asyncio.Event();gate=asyncio.Event()
 async def loader(k):start.set();await gate.wait();return k
 t=asyncio.create_task(c.get('a',loader));await start.wait();j=asyncio.create_task(c.get('a',loader));await tick();gate.set()
 for _ in range(4):await tick()
 out['coalesced_callers_both_done_after_loader_returns']=t.done() and j.done()
 cl=asyncio.create_task(c.close());await tick();out['close_done_with_coalesced_waiter']=cl.done()
 for task in (j,t,cl):
  if not task.done():task.cancel()
 await asyncio.gather(j,t,cl,return_exceptions=True)
 # Remove any implementation-created callbacks before next scenario.
 for _ in range(3):await tick()
 c=cache();gate=asyncio.Event();start=asyncio.Event();active=0;peak=0
 async def secondloader(k):
  nonlocal active,peak
  active+=1;peak=max(peak,active)
  if k=='a':start.set()
  try:await gate.wait();return k
  finally:active-=1
 t=asyncio.create_task(c.get('a',secondloader));await start.wait();t.cancel();await asyncio.gather(t,return_exceptions=True)
 b=asyncio.create_task(c.get('b',secondloader));await tick();out['peak_after_only_waiter_cancelled']=peak
 gate.set();await b;await c.close()
 c=cache()
 async def instant(k):return k
 t=asyncio.create_task(c.get('a',instant));cl=asyncio.create_task(c.close());await cl;await tick()
 out['prestart_close_caller_done']=t.done()
 if not t.done():t.cancel()
 await asyncio.gather(t,return_exceptions=True)
 # Cancellation of a waiter queued for admission must not leave an unstartable shared state.
 c=cache();gate=asyncio.Event();start=asyncio.Event()
 async def blocked(k):start.set();await gate.wait();return k
 t=asyncio.create_task(c.get('block',blocked));await start.wait();q=asyncio.create_task(c.get('x',instant));await tick();q.cancel();await asyncio.gather(q,return_exceptions=True)
 state=c._inflight.get('x');out['cancelled_admission_leaves_state_without_loader']=state is not None and state.task is None
 gate.set();await t;await c.close()
 for _ in range(3):await tick()
 # Teardown completion: close should await a loader's cancellation cleanup.
 c=cache();started=asyncio.Event();cleanup_started=asyncio.Event();cleanup_release=asyncio.Event()
 async def cleanup_loader(k):
  started.set()
  try:await asyncio.Event().wait()
  except asyncio.CancelledError:
   cleanup_started.set();await cleanup_release.wait();raise
 t=asyncio.create_task(c.get('cleanup',cleanup_loader));await started.wait();cl=asyncio.create_task(c.close());await cleanup_started.wait()
 await tick();out['close_returned_while_loader_cleanup_blocked']=cl.done()
 cleanup_release.set();await asyncio.gather(t,cl,return_exceptions=True)
 for _ in range(3):await tick()
 # Completed-future tracking should not grow with historical misses.
 c=cache()
 for i in range(20):await c.get(i,instant)
 out['tracked_futures_after_20_successes']=len(c._all_futures) if hasattr(c,'_all_futures') else 'not tracked'
 await c.close()
 for _ in range(3):await tick()
 return out
async def main():
 for label in 'AB':print(label,json.dumps(await checks(load(label))))
asyncio.run(main())
