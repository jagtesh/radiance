import pathlib,subprocess,datetime,json
root=pathlib.Path('runtime/krea-quality-investigation');conf=pathlib.Path('radiance.conf');original=conf.read_bytes()
a=b'lora-delta = cache                 # O-3:';b=b'lora-delta = off                   # O-3:'
assert original.count(a)==1
(root/'original-radiance.conf').write_bytes(original)
log=[]
def note(s):
 t=datetime.datetime.now(datetime.timezone.utc).isoformat();log.append(t+' '+s);(root/'switch-log.txt').write_text('\n'.join(log)+'\n');print(t,s,flush=True)
def reload():
 r=subprocess.run(['systemctl','reload','radiance-manager'],capture_output=True,text=True,timeout=120);note('reload exit='+str(r.returncode)+' '+r.stdout+r.stderr);r.check_returncode()
try:
 note('begin temporary lora-delta=off switch');conf.write_bytes(original.replace(a,b));reload()
 subprocess.run(['python3',str(root/'run_exact_matrix.py')],check=True)
finally:
 current=conf.read_bytes()
 if current==original.replace(a,b):conf.write_bytes(original)
 elif b in current:conf.write_bytes(current.replace(b,a));note('preserved concurrent unrelated config edits during restore')
 else:raise RuntimeError('unexpected config while restoring; original snapshot available')
 note('restored lora-delta=cache');reload();note('restoration reload complete')
 subprocess.run(['journalctl','-u','radiance-manager','--since','20 minutes ago','--no-pager'],stdout=(root/'ab-worker-full-log.txt').open('w'),check=True)
