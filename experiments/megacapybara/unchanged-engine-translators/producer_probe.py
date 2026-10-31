#!/usr/bin/env python3
"""Synthetic real-GPU observer check; no-op producer, independent known data."""
import argparse,ctypes as c,json,os,struct,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/'ptx-port'))
from driver_probe import Driver
ap=argparse.ArgumentParser();ap.add_argument('--bad',choices=('input','quant'),required=True);args=ap.parse_args()
sentinel=Path(os.environ['MC_TENSOR_SENTINEL']);sentinel.unlink(missing_ok=True)
directory=Path(os.environ['MC_TENSOR_OUTPUT_DIR']);directory.mkdir(parents=True,exist_ok=False)
d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so.1'))
library=c.c_void_p();data=None
try:
    lib=d.lib
    signatures={'cuLibraryLoadData':[c.POINTER(c.c_void_p),c.c_void_p,c.c_void_p,c.c_void_p,c.c_uint,c.c_void_p,c.c_void_p,c.c_uint],
                'cuLibraryGetKernel':[c.POINTER(c.c_void_p),c.c_void_p,c.c_char_p],
                'cuKernelGetFunction':[c.POINTER(c.c_void_p),c.c_void_p], 'cuLibraryUnload':[c.c_void_p]}
    for name,sig in signatures.items():
        f=getattr(lib,name);f.argtypes=sig;f.restype=c.c_int;d.api[name]=f
    name='producer21add_norm_quant_kernel'
    types=['u64']*4+['u32','u64','u32','u64','u32','u32','u32']
    ptx='.version 8.0\n.target sm_80\n.address_size 64\n.visible .entry '+name+'('+','.join(f'.param .{t} p{i}' for i,t in enumerate(types))+'){ret;}\n'
    data=c.create_string_buffer(ptx.encode());option=c.c_int(1)
    d.call('cuLibraryLoadData',c.byref(library),data,None,None,0,c.byref(option),None,1)
    kernel=c.c_void_p();function=c.c_void_p();d.call('cuLibraryGetKernel',c.byref(kernel),library,name.encode());d.call('cuKernelGetFunction',c.byref(function),kernel)
    floats=struct.pack('<I',0x7fc00001 if args.bad=='input' else 0x3f800000)*5120
    quant=bytes([0x7f if args.bad=='quant' else 0x38])*5120;scale=bytes([127])*160
    values=[d.allocate(floats),c.c_uint64(0),d.allocate(quant),d.allocate(scale),c.c_int(1),c.c_uint64(0),c.c_int(0),c.c_uint64(0),c.c_int(0),c.c_int(0),c.c_int(0)]
    sentinel.touch()
    stream=c.c_void_p();d.call('cuStreamCreate',c.byref(stream),1)
    parameters=(c.c_void_p*len(values))(*[c.addressof(v) for v in values])
    d.call('cuLaunchKernel',function,1,1,1,32,1,1,0,stream,parameters,None);d.call('cuCtxSynchronize')
    assert d.read_checked(values[0])==floats and d.read_checked(values[2])==quant and d.read_checked(values[3])==scale
    assert (directory/'scan-1-capture-complete').exists()
    assert (directory/'scan-1-producer-post-f32.bin').read_bytes()==floats
    assert (directory/'scan-1-producer-quant.bin').read_bytes()==quant
    assert (directory/'scan-1-producer-scales.bin').read_bytes()==scale
    d.call('cuStreamDestroy_v2',stream);d.call('cuLibraryUnload',library)
    print(json.dumps(dict(passed=True,scope=__doc__,bad=args.bad,all_input_bytes_unchanged=True,captures_exact=True)))
finally:d.close()
