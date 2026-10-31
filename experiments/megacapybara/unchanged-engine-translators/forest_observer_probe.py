#!/usr/bin/env python3
"""Real original multi/commit kernels through exact fatbin/hash hook and metadata observer.

Single-slot branch metadata and selected-path proof; independent numerical reference
is inherited from the recovered whole-kernel fixture. No native scheduler claim.
"""
import argparse,ctypes as c,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parents[1]/'ptx-port'))
from driver_probe import Driver
from gdn_verify_probe import make_case,outputs,reference
from migrate_ptx import module_text,entry_spans

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False);report={'passed':False,'cases':[],'scope':__doc__};d=None
 try:
  text=module_text(Path(__file__).parents[1]/'recovered-full-v1.38','full-012.ptx.xz');spans=entry_spans(text)
  d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so.1'))
  signatures={'cuLibraryLoadData':[c.POINTER(c.c_void_p),c.c_void_p,c.c_void_p,c.c_void_p,c.c_uint,c.c_void_p,c.c_void_p,c.c_uint],'cuLibraryGetKernel':[c.POINTER(c.c_void_p),c.c_void_p,c.c_char_p],'cuKernelGetFunction':[c.POINTER(c.c_void_p),c.c_void_p],'cuLibraryUnload':[c.c_void_p]}
  for n,s in signatures.items():f=getattr(d.lib,n);f.argtypes=s;f.restype=c.c_int;d.api[n]=f
  data=c.create_string_buffer(Path('/tmp/mc-unchanged-translators/fatbins/fatbin-12.bin').read_bytes());library=c.c_void_p();option=c.c_int(1);d.call('cuLibraryLoadData',c.byref(library),data,None,None,0,c.byref(option),None,1)
  def function(symbol):
   kernel=c.c_void_p();fn=c.c_void_p();d.call('cuLibraryGetKernel',c.byref(kernel),library,symbol.encode());d.call('cuKernelGetFunction',c.byref(fn),kernel);return fn
  commit_fn=function(next(n for n,_,_ in spans if '22deltanet_commit_kernelE' in n));stream=c.c_void_p();d.call('cuStreamCreate',c.byref(stream),1)
  for capacity,rows,packed in [(4,4,False),(16,16,False),(16,3,True)]:
   fn=function(next(n for n,_,_ in spans if f'28deltanet_verify_multi_kernelILi{capacity}ELb0E' in n));arrays=make_case(rows,3,'random');table=arrays[7];table[60]=1;table[666]=0;table[667]=rows;parents=[-1]+[(i-1)//2 for i in range(1,rows)];depths=[];masks=[]
   for i,parent in enumerate(parents):depths.append(0 if parent<0 else depths[parent]+1);masks.append((1<<i)|(0 if parent<0 else masks[parent]))
   table[61:61+rows]=depths;table[181:181+rows]=parents;table[301:301+rows]=masks;path=[];node=rows-1
   while node>=0:path.append(node);node=parents[node]
   path=path[::-1];table[421:421+len(path)]=path;table[30]=len(path)
   expected_cache,expected,_,_=reference(arrays,rows,3,parents);selected=[x.copy() for x in arrays];selected[0]=arrays[0][path];selected[1]=arrays[1][path];_,_,expected_state,expected_ring=reference(selected,len(path),3)
   data=[x.tobytes() for x in arrays[:7]]+[np.full((rows,48,259),-991,dtype='<f4').tobytes(),np.full((rows,10240),-991,dtype='<f4').tobytes(),bytes([0xa7])*(rows*6144),bytes([0xa7])*(rows*192),table.tobytes()];first=len(d.allocations)
   try:
    p=[d.allocate(x) for x in data];params=p+[c.c_int(0 if packed else rows),c.c_int(0),c.c_uint64(1),c.c_uint64(0)]
    argv=(c.c_void_p*len(params))(*(c.addressof(v) for v in params));d.call('cuLaunchKernel',fn,48,1,1,256,1,1,32768,stream,argv,None);d.call('cuCtxSynchronize')
    got=outputs(d.read_checked(p[9]),d.read_checked(p[10]),rows);ratio=float(np.max(np.abs(got-expected)/(.063*np.abs(expected)+.00012)));assert ratio<=1
    ring=d.allocate(data[5]);state=d.allocate(data[6]);d.launch(commit_fn,[p[7],p[8],ring,state,p[11],c.c_int(0 if packed else len(path)),c.c_int(rows),c.c_int(0 if packed else rows),c.c_uint64(1)],(48,1,1),block=512,stream=stream);d.call('cuCtxSynchronize')
    assert d.read_checked(ring)==expected_ring.tobytes();actual=np.frombuffer(d.read_checked(state),'<f2').reshape(expected_state.shape).astype(float);wanted=expected_state.astype(float);ulp=np.maximum(np.nextafter(expected_state,np.float16(np.inf)).astype(float)-wanted,wanted-np.nextafter(expected_state,np.float16(-np.inf)).astype(float));assert np.all(abs(actual-wanted)<=np.maximum(ulp,.00001))
    for i in list(range(7))+[11]:assert d.read_checked(p[i])==data[i]
    report['cases'].append(dict(capacity=capacity,rows=rows,packed=packed,parents=parents,selected_path=path,quantized_output_ratio=ratio,commit_ring_exact=True,inputs_and_guards=True))
   finally:
    while len(d.allocations)>first:ptr,_,_=d.allocations.pop();d.call('cuMemFree_v2',ptr)
  d.call('cuStreamDestroy_v2',stream);d.call('cuLibraryUnload',library);report['passed']=True
 finally:
  if d:d.close()
  (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({'passed':report['passed'],'cases':len(report['cases'])}))
if __name__=='__main__':main()
