#!/usr/bin/env python3
"""Official CPython remote-exec protocol for embedded GDB's loaded shared runtime.

This addresses sys.remote_exec's failed runtime lookup on GDB. Only /usr/bin/gdb
is eligible; original native inferior memory/code is never written. Exact protocol:
https://github.com/python/cpython/blob/v3.14.4/Python/remote_debugging.c
"""
from pathlib import Path
import hashlib,json,os,struct,re,subprocess

def enqueue(pid,script):
 proc=Path('/proc')/str(pid);exe=proc/'exe';assert exe.resolve()==Path('/usr/bin/gdb').resolve(),'Only our GDB debugger is eligible'
 script=Path(script).resolve();assert script.is_file() and 'experiments/megacapybara/results/' in str(script)
 layout_path=Path(__file__).with_name('python_debug_offset_layout.json');layout=json.loads(layout_path.read_text())
 maps=(proc/'maps').read_text().splitlines();mapped=[line.split() for line in maps if 'libpython3.14.so' in line and line.split()[2]=='00000000'];assert len(mapped)==1
 mapping=mapped[0];base=int(mapping[0].split('-')[0],16);library=Path(mapping[-1]);assert library.name.startswith('libpython3.14.so')
 sections=subprocess.check_output(['readelf','-SW',str(library)],text=True);section=re.search(r'\s+\.PyRuntime\s+PROGBITS\s+([0-9a-fA-F]+)',sections);assert section;runtime=base+int(section[1],16)
 fd=os.open(proc/'mem',os.O_RDWR)
 def read(addr,size):data=os.pread(fd,size,addr);assert len(data)==size;return data
 def u64(addr):return struct.unpack('<Q',read(addr,8))[0]
 def write(addr,data):assert os.pwrite(fd,data,addr)==len(data)
 try:
  offsets=read(runtime,layout['size']);assert offsets[:8]==b'xdebugpy',repr(offsets[:8]);version=struct.unpack_from('<Q',offsets,8)[0];assert version>>16==0x30e,hex(version);assert struct.unpack_from('<Q',offsets,16)[0]==0,'GIL build required'
  def offset(name):return struct.unpack_from('<Q',offsets,layout[name])[0]
  interp=u64(runtime+offset('runtime_interpreters_head'));assert interp,'No interpreter'
  assert struct.unpack('<i',read(interp+offset('debug_remote_enabled'),4))[0]==1,'Embedded GDB Python disables remote debugging'
  thread=u64(interp+offset('interpreter_threads_main'))
  if not thread:
   # Embedded GDB does not set threads.main. The same official protocol
   # supports explicit tid selection; choose ONLY the debugger's main OS tid.
   thread=u64(interp+offset('interpreter_threads_head'))
   for _ in range(32):
    if not thread or u64(thread+offset('thread_native_id'))==pid:break
    thread=u64(thread+offset('thread_next'))
  assert thread and u64(thread+offset('thread_native_id'))==pid,'No matching debugger main Python thread'
  support=thread+offset('thread_remote_support');payload=os.fsencode(script)+b'\0';assert len(payload)<=offset('support_script_path_size')
  pending=support+offset('support_pending_call');assert struct.unpack('<i',read(pending,4))[0]==0,'A prior remote request is pending'
  # Same three writes and ordering as CPython send_exec_to_proc_handle.
  write(support+offset('support_script_path'),payload);write(pending,struct.pack('<i',1))
  breaker=thread+offset('thread_eval_breaker');value=u64(breaker);write(breaker,struct.pack('<Q',value|layout['please_stop_bit']))
  return {'debugger_pid':pid,'debugger_executable':str(exe.resolve()),'embedded_library':str(library),'embedded_library_sha256':hashlib.sha256(library.read_bytes()).hexdigest(),'version':hex(version),'payload':str(script),'payload_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),'scope':'Official CPython remote-exec request in GDB Python only; no native-inferior memory/code writes'}
 finally:os.close(fd)
