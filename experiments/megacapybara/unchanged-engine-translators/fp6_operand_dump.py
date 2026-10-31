#!/usr/bin/env python3
"""Diagnostic instrumentation of original FP6 GEMV MMA operand registers.

The instrumented payload is separate from native inference and may change
register pressure/scheduling. It cannot establish uninstrumented parity.
"""
import argparse,ctypes as c,hashlib,json,re,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parents[1]/'ptx-port'))
from driver_probe import Driver
from migrate_ptx import module_text,entry_spans,isolate_module
from lower_mxf import lower,PATTERN

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--failure',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--post',action='store_true');a=ap.parse_args();a.out.mkdir(exist_ok=False,parents=True)
 report=dict(passed=False,scope=__doc__,cases=[]);d=None
 try:
  original=module_text(Path(__file__).parents[1]/'recovered-full-v1.38','full-015.ptx.xz');spans=entry_spans(original);name=next(n for n,_,_ in spans if '14mx_gemv_kernelILNS0_8MxFormatE2ELi1EE' in n)
  source=isolate_module(original,name,spans);stage=0
  def instrument(m):
   nonlocal stage
   at,bt,ds,aa,bb,cs,sa,ba,ta,sb,bs,tb=m.groups();assert at=='e2m3' and bt=='e4m3'
   registers=[x.strip() for x in (aa+','+bb+','+sa+','+sb).split(',')];assert len(registers)==8
   stride=48 if a.post else 32
   block=['{ .reg .b32 %dbg_tid; .reg .b64 %dbg_addr;','mov.u32 %dbg_tid, %tid.x;',f'mul.wide.u32 %dbg_addr, %dbg_tid, {stride};',f'add.u64 %dbg_addr, %dbg_addr, {65536+stage*256*stride};','add.u64 %dbg_addr, %dbg_addr, %rd1;']
   block += [f'st.global.u32 [%dbg_addr+{i*4}], {reg};' for i,reg in enumerate(registers)]
   post=[]
   if a.post:
    post=block[:5]+[f'st.global.u32 [%dbg_addr+{32+i*4}], {reg.strip()};' for i,reg in enumerate(ds.split(','))]+['}']
   stage+=1;return '\n'.join(block+['}',m[0]]+post)
  source=PATTERN.sub(instrument,source);assert stage==8
  payload,count=lower(source);assert count==8;(a.out/'instrumented.ptx').write_text(payload)
  report['payload_sha256']=hashlib.sha256(payload.encode()).hexdigest();d=Driver(Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so.1'));fn,_=d.module(payload.encode(),name)
  inputs=[(a.failure/f'failure-input-{i}.bin').read_bytes() for i in range(4)]
  expected=np.frombuffer((a.failure/'failure-expected.bin').read_bytes(),'<f4').reshape(8,128);x=np.frombuffer(inputs[2],np.uint8).reshape(8,256)
  output_bytes=65536+8*256*(48 if a.post else 32)
  for repeat in range(3):
   pointers=[d.allocate(v) for v in inputs+[bytes(output_bytes)]];params=pointers+[c.c_int(v) for v in (8,128,256,256,0,0)]
   d.launch(fn,params,(1,1,1),block=256);d.call('cuCtxSynchronize');raw=d.read_checked(pointers[4]);(a.out/f'output-{repeat}.bin').write_bytes(raw)
   for i in range(4):assert d.read_checked(pointers[i])==inputs[i]
   actual=np.frombuffer(raw,'<f4',count=8*128).reshape(8,128);dump=np.frombuffer(raw,'<u4',offset=65536).reshape(8,256,12 if a.post else 8)
   bad_a=[];bad_b=[];bad_scales=[];bad_d=[]
   for s in range(8):
    for tid in range(256):
     lane=tid%32
     for reg in range(4):
      for byte in range(4):
       got=int(dump[s,tid,reg]>>(8*byte))&255
       if got!=40:bad_a.append(dict(stage=s,tid=tid,reg=reg,byte=byte,actual=got,expected=40))
     for reg in range(2):
      for byte in range(4):
       got=int(dump[s,tid,4+reg]>>(8*byte))&255;want=int(x[lane//4,s*32+reg*16+(lane%4)*4+byte])
       if got!=want:bad_b.append(dict(stage=s,tid=tid,reg=reg,byte=byte,actual=got,expected=want))
     for reg in (6,7):
      if dump[s,tid,reg]!=0x7f7f7f7f:bad_scales.append(dict(stage=s,tid=tid,reg=reg,actual=int(dump[s,tid,reg])))
     if a.post:
      for reg in range(4):
       # Original sites reuse the accumulator across eight K32 operations.
       mrow=2*(lane%4)+reg%2;codes=x[mrow,:(s+1)*32]
       values=np.where(codes==0x38,1,np.where(codes==0x40,2,np.where(codes==0xb8,-1,0)))
       want=-float(values.sum());got=float(dump[s,tid,8+reg].view('<f4'))
       if got!=want:bad_d.append(dict(stage=s,tid=tid,reg=reg,actual=got,expected=want))
   case=dict(repeat=repeat,output_exact=np.array_equal(actual,expected),output_max_error=float(np.max(np.abs(actual-expected))),output_locations=np.argwhere(actual!=expected).tolist(),a_mismatches=len(bad_a),b_mismatches=len(bad_b),scale_mismatches=len(bad_scales),d_mismatches=len(bad_d),a_first=bad_a[:24],b_first=bad_b[:24],scale_first=bad_scales[:24],d_first=bad_d[:24],immutable_inputs_and_guards=True)
   report['cases'].append(case);print(json.dumps(case),flush=True)
   while d.allocations:ptr,_,_=d.allocations.pop();d.call('cuMemFree_v2',ptr)
  report['passed']=True
 finally:
  if d:d.close()
  (a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
