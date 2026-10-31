#!/usr/bin/env python3
"""Original selector-walk through library API; read-only observer vs CPU oracle."""
import ctypes as c
import json
from pathlib import Path
import sys
import argparse
sys.path.insert(0,str(Path(__file__).parents[1]/'ptx-port'))
from driver_probe import Driver
from isolate import WALK_SYMBOL,isolate
from migrate_ptx import module_text
from walk_probe import check_case

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(exist_ok=False,parents=True)
 report=dict(passed=False,cases=[],scope=__doc__);d=None
 try:
  text=module_text(Path(__file__).parents[1]/'recovered-full-v1.38','full-016.ptx.xz');ptx=isolate(text,WALK_SYMBOL).encode()
  d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so.1'))
  signatures={'cuLibraryLoadData':[c.POINTER(c.c_void_p),c.c_void_p,c.c_void_p,c.c_void_p,c.c_uint,c.c_void_p,c.c_void_p,c.c_uint], 'cuLibraryGetKernel':[c.POINTER(c.c_void_p),c.c_void_p,c.c_char_p], 'cuKernelGetFunction':[c.POINTER(c.c_void_p),c.c_void_p], 'cuLibraryUnload':[c.c_void_p]}
  for n,sig in signatures.items():f=getattr(d.lib,n);f.argtypes=sig;f.restype=c.c_int;d.api[n]=f
  payload=c.create_string_buffer(ptx);library=c.c_void_p();option=c.c_int(1)
  d.call('cuLibraryLoadData',c.byref(library),payload,None,None,0,c.byref(option),None,1)
  kernel=c.c_void_p();fn=c.c_void_p();d.call('cuLibraryGetKernel',c.byref(kernel),library,WALK_SYMBOL.encode());d.call('cuKernelGetFunction',c.byref(fn),kernel)
  stream=c.c_void_p();d.call('cuStreamCreate',c.byref(stream),1)
  launch=d.launch
  def selected_launch(fn,pointers,grid,**kw):kw.setdefault('stream',stream);return launch(fn,pointers,grid,**kw)
  d.launch=selected_launch
  for spec in [(1,1,'zero',0.,1.,False,True,False),(1,2,'zero',1.,.5,False,False,False),(3,3,'dyadic',.7,.95,False,True,False),(1,4,'signed',1.,1.,True,True,False)]:report['cases'].append(check_case(d,fn,*spec))
  d.call('cuStreamDestroy_v2',stream);d.call('cuLibraryUnload',library);report['passed']=True
 finally:
  if d:d.close()
  (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(passed=report['passed'],cases=len(report['cases']))))
if __name__=='__main__':main()
