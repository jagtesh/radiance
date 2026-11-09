import asyncio,itertools,math
# Exhaustive integer start enumeration for independently constructed tiny instance.
d={'a':1,'b':10,'c':1,'d':10}
best=999; non_delay_best=999
for sa,sb,sc,sd in itertools.product(range(22),repeat=4):
 s=dict(zip(d,(sa,sb,sc,sd))); end={j:s[j]+d[j] for j in d}
 if sc<end['a'] or sd<end['c']:continue
 if sb<end['c'] and sc<end['b']:continue
 if any(sum(s[j]<=t<end[j] for j in d)>2 for t in range(32)):continue
 m=max(end.values());best=min(best,m)
 # Non-delay requires starting B and A at zero, as both initially ready and compatible.
 if sa==0 and sb==0:non_delay_best=min(non_delay_best,m)
print('idle counterexample optimum:',best,'non-delay optimum:',non_delay_best)
# Printed bounds for two active duration-10 jobs begun at 0, observed at t=9.
print('remaining-work bound at t=9:',9+math.ceil(20/2),'actual completion:',10)
async def task_check():
 t=asyncio.create_task(asyncio.Event().wait())
 try:
  try:t.set_result(1)
  except Exception as e: print('Task.set_result:',type(e).__name__,str(e))
 finally:
  t.cancel()
  await asyncio.gather(t,return_exceptions=True)
asyncio.run(task_check())
