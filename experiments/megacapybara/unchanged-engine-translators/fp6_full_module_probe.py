#!/usr/bin/env python3
"""Real original-fatbin→hash-selected fullmodule→all eight small GEMV lookups."""
import ctypes as c,json,sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/'ptx-port'))
from driver_probe import Driver
from migrate_ptx import module_text,entry_spans

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(exist_ok=False,parents=True);report=dict(passed=False,kernels=[]);d=None
 try:
  d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so.1'))
  signatures={'cuLibraryLoadData':[c.POINTER(c.c_void_p),c.c_void_p,c.c_void_p,c.c_void_p,c.c_uint,c.c_void_p,c.c_void_p,c.c_uint], 'cuLibraryGetKernel':[c.POINTER(c.c_void_p),c.c_void_p,c.c_char_p], 'cuKernelGetFunction':[c.POINTER(c.c_void_p),c.c_void_p], 'cuLibraryUnload':[c.c_void_p]}
  for n,sig in signatures.items():f=getattr(d.lib,n);f.argtypes=sig;f.restype=c.c_int;d.api[n]=f
  payload=c.create_string_buffer(Path('/tmp/mc-unchanged-translators/fatbins/fatbin-15.bin').read_bytes());library=c.c_void_p();option=c.c_int(1)
  d.call('cuLibraryLoadData',c.byref(library),payload,None,None,0,c.byref(option),None,1)
  text=module_text(Path(__file__).parents[1]/'recovered-full-v1.38','full-015.ptx.xz')
  names=[n for n,_,_ in entry_spans(text) if '14mx_gemv_kernelILNS0_8MxFormatE' in n];assert len(names)==8
  for name in names:
   kernel=c.c_void_p();function=c.c_void_p();d.call('cuLibraryGetKernel',c.byref(kernel),library,name.encode());d.call('cuKernelGetFunction',c.byref(function),kernel);report['kernels'].append(dict(symbol=name,loaded=True));print(name,flush=True)
  d.call('cuLibraryUnload',library);report['passed']=True
 finally:
  if d:d.close()
  (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(passed=report['passed'],entries=len(report['kernels']))))
if __name__=='__main__':main()
