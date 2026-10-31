"""Explicit baseline-only local warmup-length register adaptation inside GDB.

This modifies EAX once; it is not observation-only native execution. The native
Engine/Settings memory and normal Engine::forget call are retained.
"""
import gdb,hashlib,json,struct,time
from pathlib import Path

def apply(config):
 out=Path(config['output']);inferior=gdb.selected_inferior();expected=config['original_context'];short=config['warmup_context'];assert short==1024 and expected==4096
 pc=int(gdb.parse_and_eval('$pc'));assert pc==int(gdb.parse_and_eval(config['override_location']))
 observed=inferior.read_memory(pc,len(bytes.fromhex(config['site_bytes']))).tobytes();assert observed.hex()==config['site_bytes'],'Warmup local instruction guard mismatch'
 assert int(gdb.parse_and_eval('$eax'))==expected
 engine=int(gdb.parse_and_eval(config['engine_expr']));settings=int(gdb.parse_and_eval(config['settings_expr']));offset=config['settings_context_offset'];assert struct.unpack('<Q',inferior.read_memory(settings+offset,8).tobytes())[0]==expected
 engine_before=inferior.read_memory(engine,config['engine_bytes']).tobytes();settings_before=inferior.read_memory(settings,offset+8).tobytes()
 gdb.execute('set $eax = '+str(short))
 engine_after=inferior.read_memory(engine,config['engine_bytes']).tobytes();settings_after=inferior.read_memory(settings,offset+8).tobytes();assert engine_before==engine_after and settings_before==settings_after
 state={'scope':'Explicit baseline-only one-time EAX change for warmup prompt lengths; native code/Engine/Settings/context allocation unchanged; not unchanged native execution','original_site':config['original_site'],'observed_site_address':pc,'instruction_bytes':observed.hex(),'instruction_sha256':hashlib.sha256(observed).hexdigest(),'before':expected,'after':int(gdb.parse_and_eval('$eax')),'derived_prompt_lengths':[short-400,short-200],'settings_context_before':expected,'settings_context_after':struct.unpack('<Q',settings_after[offset:offset+8])[0],'engine_snapshot_bytes':len(engine_before),'engine_snapshot_sha256_before':hashlib.sha256(engine_before).hexdigest(),'engine_snapshot_sha256_after':hashlib.sha256(engine_after).hexdigest(),'settings_snapshot_sha256_before':hashlib.sha256(settings_before).hexdigest(),'settings_snapshot_sha256_after':hashlib.sha256(settings_after).hexdigest(),'normal_forget_completed':False,'monotonic':time.monotonic()}
 (out/'warmup-override.json').write_text(json.dumps(state,indent=2)+'\n')
 current=[b for b in gdb.breakpoints() or () if b.enabled and b.type==gdb.BP_HARDWARE_BREAKPOINT and any(l.address==pc for l in b.locations)];assert len(current)==1;current[0].enabled=False
 class AfterForget(gdb.Breakpoint):
  def __init__(self):super().__init__(config['after_forget_location'],type=gdb.BP_HARDWARE_BREAKPOINT,internal=True)
  def stop(self):
   try:
    current_context=struct.unpack('<Q',inferior.read_memory(settings+offset,8).tobytes())[0];assert current_context==expected
    where=int(gdb.parse_and_eval('$pc'));previous=inferior.read_memory(where-5,5).tobytes();assert previous.hex()==config['forget_call_bytes'],'Normal forget return-site call guard mismatch'
    state.update(normal_forget_completed=True,normal_forget_return_site=config['original_forget_return_site'],settings_context_after_forget=current_context,forget_return_monotonic=time.monotonic())
    namespace={};source=Path(config['token_source']);exec(compile(source.read_text(),str(source),'exec'),namespace);token_config=dict(config['token_config']);token_config['replace_location']=config['forget_replace_location'];namespace['install'](token_config)
    state['enabled_hardware_slots_after_handoff']=sum(b.enabled and b.type==gdb.BP_HARDWARE_BREAKPOINT for b in gdb.breakpoints() or ());assert state['enabled_hardware_slots_after_handoff']<=4
    (out/'warmup-override.json').write_text(json.dumps(state,indent=2)+'\n');return False
   except Exception as error:
    (out/'warmup-override-error.json').write_text(json.dumps({'error':repr(error)},indent=2)+'\n');return True
 observer=AfterForget();gdb._mc_warmup_forget_observer=observer;assert sum(b.enabled and b.type==gdb.BP_HARDWARE_BREAKPOINT for b in gdb.breakpoints() or ())<=4
