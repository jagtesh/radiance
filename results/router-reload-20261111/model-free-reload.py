import concurrent.futures, json, os, pathlib, signal, socket, subprocess, time, urllib.request, urllib.error
root=pathlib.Path('/opt/radiance/results/router-reload-20261111');root.mkdir(parents=True,exist_ok=True)
tmp=pathlib.Path('/tmp/radiance-reload-fixture');tmp.mkdir(exist_ok=True)
(tmp/'responder.py').write_text('''import http.server,json,os,sys,time,pathlib
class H(http.server.BaseHTTPRequestHandler):
 def do_GET(self):
  if self.path=="/hold":
   pathlib.Path(sys.argv[3]).write_text("entered")
   time.sleep(.6)
  self.send_response(200);self.end_headers();self.wfile.write(json.dumps({"pid":os.getpid(),"label":sys.argv[2]}).encode())
 def log_message(self,*args): pass
http.server.ThreadingHTTPServer(("127.0.0.1",int(sys.argv[1])),H).serve_forever()
''')
def port():
 s=socket.socket();s.bind(('127.0.0.1',0));p=s.getsockname()[1];s.close();return p
ports={x:port() for x in ('router','a','b','c')};cfg=tmp/'config.yaml';log=tmp/'server.log';hold=tmp/'hold'
def config(version):
 s=f'healthCheckTimeout: 5\napiKeys: ["{version}"]\nstore: {{path: "{tmp}/state.sqlite"}}\nrouting:\n  router:\n    use: capacity\n    settings:\n      capacity:\n        pools: {{ram: 100}}\nmodels:\n'
 for name in ('a','b')+(('c',) if version=='new' else ()):
  label=('new-b' if version=='new' and name=='b' else name)
  s+=f'  {name}:\n    cmd: \'/usr/bin/python3 {tmp}/responder.py {ports[name]} {label} {hold}\'\n    proxy: http://127.0.0.1:{ports[name]}\n    checkEndpoint: /health\n    capacities: {{ram: 1}}\n    capabilities: {{disableAuto: true}}\n'
  if name=='c':s+='    aliases: [alias-c]\n'
 cfg.write_text(s)
def get(path,key='new'):
 req=urllib.request.Request(f'http://127.0.0.1:{ports["router"]}'+path,headers={'Authorization':'Bearer '+key})
 try:
  with urllib.request.urlopen(req,timeout=8) as r:return r.status,r.read().decode()
 except urllib.error.HTTPError as e:return e.code,e.read().decode()
def wait(pred,timeout=12):
 end=time.monotonic()+timeout
 while time.monotonic()<end:
  try:
   v=pred()
   if v:return v
  except (OSError,ValueError):pass
  time.sleep(.025)
 raise RuntimeError('timed out')
config('old')
f=log.open('w');p=subprocess.Popen(['/opt/radiance/build/llama-swap-next/llama-swap.reload','-config',str(cfg),'-listen',f'127.0.0.1:{ports["router"]}','-watch-config=false'],stdout=f,stderr=subprocess.STDOUT)
receipt={'scope':'CPU-only Python responder processes, no model inference','router_pid':p.pid,'checks':{}}
try:
 wait(lambda:get('/health','old')[0]==200)
 a=json.loads(get('/upstream/a/health','old')[1]);b=json.loads(get('/upstream/b/health','old')[1])
 config('new')
 with concurrent.futures.ThreadPoolExecutor() as pool:
  active=pool.submit(get,'/upstream/a/hold','old');wait(hold.exists)
  p.send_signal(signal.SIGHUP)
  status,body=active.result();assert status==200 and json.loads(body)['pid']==a['pid']
 wait(lambda:'configuration reloaded' in log.read_text())
 assert p.poll() is None
 anew=json.loads(get('/upstream/a/health')[1]);bnew=json.loads(get('/upstream/b/health')[1]);c=json.loads(get('/upstream/alias-c/health')[1])
 assert anew['pid']==a['pid'];assert bnew['pid']!=b['pid'] and bnew['label']=='new-b';assert c['label']=='c'
 assert get('/v1/models','old')[0]==401 and get('/v1/models')[0]==200
 receipt['checks'].update({'active_request_finished':True,'unchanged_worker_pid_preserved':True,'changed_worker_new_command_on_next_load':True,'added_route_and_alias':True,'auth_generation_atomic':True,'router_pid_preserved':True})
 cfg.write_text('models: [not valid syntax for models]\n');p.send_signal(signal.SIGHUP)
 wait(lambda:'failed to reload config' in log.read_text())
 assert get('/v1/models')[0]==200 and json.loads(get('/upstream/a/health')[1])['pid']==a['pid']
 receipt['checks']['invalid_config_preserves_routes_auth_and_worker']=True
 receipt['worker_pids']={'a_before':a['pid'],'a_after':anew['pid'],'b_before':b['pid'],'b_after':bnew['pid']}
 receipt['passed']=True
finally:
 p.send_signal(signal.SIGTERM)
 try:p.wait(timeout=10)
 except subprocess.TimeoutExpired:p.kill();p.wait()
 f.close();(root/'model-free-reload-server.log').write_text(log.read_text());(root/'model-free-reload.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
