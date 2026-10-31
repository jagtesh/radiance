"""Record-only accepted-token hardware observer; install inside GDB Python.

Exact native handle ABI verified by original advance/handle inspection. No native
memory or instruction is changed. Only hardware debug registers are configured.
"""
import gdb,json,hashlib,time,struct
from pathlib import Path

def install(config):
 out=Path(config['output']);inferior=gdb.selected_inferior();executable=Path(gdb.current_progspace().filename).resolve()
 assert hashlib.sha256(executable.read_bytes()).hexdigest()==config['executable_sha256']
 assert not hasattr(gdb,'_mc_accepted_token_observer'),'Observer already installed'
 before=[{'number':bp.number,'location':bp.location,'enabled':bp.enabled,'type':bp.type} for bp in gdb.breakpoints() or ()]
 replace=int(gdb.parse_and_eval(config['replace_location']));selected=[]
 for bp in gdb.breakpoints() or ():
  if bp.enabled and bp.type==gdb.BP_HARDWARE_BREAKPOINT:
   if any(location.address==replace for location in bp.locations):selected.append(bp)
 assert len(selected)==1,'Expected exactly the one-shot route hardware breakpoint'
 old=selected[0];old.enabled=False
 class AcceptedTokenObserver(gdb.Breakpoint):
  def __init__(self):
   super().__init__(config['handle_location'],type=gdb.BP_HARDWARE_BREAKPOINT,internal=True);self.index=0;self.phase_counts={}
  def stop(self):
   try:
    engine=int(gdb.parse_and_eval('$rdi'));conv=int(gdb.parse_and_eval('$rsi'));token=int(gdb.parse_and_eval('$edx'))
    memory=inferior.read_memory(conv,0xb9c).tobytes();job=struct.unpack_from('<Q',memory,0)[0];slot=struct.unpack_from('<i',memory,8)[0];ordinal=struct.unpack_from('<i',memory,0xb98)[0]
    assert 0<=token<248320 and slot==0 and ordinal>0,'Unsupported token/slot/ordinal'
    phases=[('hello',out/'hello-request.json'),('json',out/'json-request.json'),('code-greedy',out/'code-greedy/request.json'),('thinking-sampled',out/'thinking-sampled/request.json')]
    existing=[(p.stat().st_mtime_ns,label) for label,p in phases if p.exists()];phase=max(existing)[1] if existing else 'warmup';key=(phase,conv,job)
    self.phase_counts[key]=self.phase_counts.get(key,0)+1;self.index+=1
    frames=[];f=gdb.newest_frame()
    while f and len(frames)<12:frames.append(f.name());f=f.older()
    value={'schema_version':1,'sequence_index':self.index,'phase':phase,'token_id':token,'native_generated_ordinal':ordinal,'ordinal_in_phase':self.phase_counts[key],'slot':slot,'conv_address':conv,'job_address':job,'frame_names':frames,'monotonic':time.monotonic()}
    with (out/'accepted-tokens.jsonl').open('a') as stream:stream.write(json.dumps(value)+'\n')
    if any(name and 'Engine::round_tree' in name for name in frames) and not(out/'first-round-tree-host-route.json').exists():
     native={}
     if config.get('engine_fields',False):
      fields=inferior.read_memory(engine+0x3a98,8).tobytes();native={'requested_draft_len':int.from_bytes(fields[:4],'little',signed=True),'tree_budget':int.from_bytes(fields[4:],'little',signed=True)}
     (out/'first-round-tree-host-route.json').write_text(json.dumps({'route':'Engine::round_tree','observed_at':'accepted-token handle call stack','original_address':'0xfcad0','frame_names':frames,**native},indent=2)+'\n')
   except Exception as error:
    (out/'token-observer-error.json').write_text(json.dumps({'error':repr(error),'observed_sequence_index':self.index},indent=2)+'\n')
   return False
 try:
  observer=AcceptedTokenObserver();gdb._mc_accepted_token_observer=observer
  after=[{'number':bp.number,'location':bp.location,'enabled':bp.enabled,'type':bp.type} for bp in gdb.breakpoints() or ()]
  assert sum(bp.enabled and bp.type==gdb.BP_HARDWARE_BREAKPOINT for bp in gdb.breakpoints() or ())<=4
 except Exception:
  if 'observer' in locals():observer.delete()
  old.enabled=True
  raise
 (out/'token-observer-install.json').write_text(json.dumps({'schema_version':1,'installed':True,'record_only':True,'installed_before_api_requests':not any(p.exists() for p in (out/'hello-request.json',out/'json-request.json')),'scope':'Exact Engine::handle accepted IDs, including stop tokens; first sequence/slot0 only; prior warmup tokens may be missed','hardware_before':before,'hardware_after':after,'replaced_breakpoint':old.number,'executable_sha256':config['executable_sha256'],'config':config,'monotonic':time.monotonic()},indent=2)+'\n')
