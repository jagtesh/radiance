#!/usr/bin/env python3
"""Real CUDA-driver CUkernel/CUfunction attribute8/9 return-value diagnostic."""
import ctypes as c,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/'ptx-port'))
from driver_probe import Driver
symbol='_ZN12megacapybara7kernels46_GLOBAL__N__e3f59836_13_decode_ops_cu_da3d7e0c28deltanet_verify_multi_kernelILi2ELb0EEEvPKfS4_S4_S4_S4_S4_P6__halfPfS7_PhS8_PKiiimm'
d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so.1'))
try:
 for n,sig in {'cuLibraryLoadData':[c.POINTER(c.c_void_p),c.c_void_p,c.c_void_p,c.c_void_p,c.c_uint,c.c_void_p,c.c_void_p,c.c_uint],'cuLibraryGetKernel':[c.POINTER(c.c_void_p),c.c_void_p,c.c_char_p],'cuKernelGetFunction':[c.POINTER(c.c_void_p),c.c_void_p],'cuLibraryUnload':[c.c_void_p]}.items():
  f=getattr(d.lib,n);f.argtypes=sig;f.restype=c.c_int;d.api[n]=f
 payload=c.create_string_buffer(Path('/tmp/mc-unchanged-translators/fatbins/fatbin-12.bin').read_bytes());lib=c.c_void_p();opt=c.c_int(1);d.call('cuLibraryLoadData',c.byref(lib),payload,None,None,0,c.byref(opt),None,1)
 k=c.c_void_p();fn=c.c_void_p();d.call('cuLibraryGetKernel',c.byref(k),lib,symbol.encode());d.call('cuKernelGetFunction',c.byref(fn),k)
 fa=d.lib.cuFuncSetAttribute;fa.argtypes=[c.c_void_p,c.c_int,c.c_int];fa.restype=c.c_int
 ka=d.lib.cuKernelSetAttribute;ka.argtypes=[c.c_int,c.c_int,c.c_void_p,c.c_int];ka.restype=c.c_int
 rows=[]
 for attr,val in [(8,32768),(9,100)]:
  rows.append(dict(api='cuKernelSetAttribute',attr=attr,value=val,real_rc=ka(attr,val,k,0)))
  rows.append(dict(api='cuFuncSetAttribute',attr=attr,value=val,real_rc=fa(fn,attr,val)))
 print(json.dumps(rows,indent=2),flush=True);d.call('cuLibraryUnload',lib)
finally:d.close()
