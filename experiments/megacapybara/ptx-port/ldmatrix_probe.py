#!/usr/bin/env python3
"""Guarded x2-transposed load tests against dense uint16 transpose coordinates."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from driver_probe import Driver
from lower_ldmatrix import lower, OPCODE


def kernel(stride,reference=False):
    op=(OPCODE.replace('.x2.','.x4.')+' {%d0,%d1,%d2,%d3},[%addr];') if reference else OPCODE+' {%d0,%d1},[%addr];'
    # Permute all 16 source rows; upper lanes repeat valid addresses for x4 reference.
    return f'''.version 9.0
.target sm_120a
.address_size 64
.shared .align 16 .b8 scratch[{8*16*stride}];
.visible .entry matrix_load(.param .u64 input,.param .u64 output){{
.reg .b32 %thread,%lane,%warp,%idx,%src,%base,%addr,%row,%col,%v; .reg .b32 %d<4>;
.reg .b64 %in,%out,%off,%p;
ld.param.u64 %in,[input]; ld.param.u64 %out,[output];
mov.u32 %thread,%tid.x; and.b32 %lane,%thread,31; shr.u32 %warp,%thread,5;
mul.lo.u32 %base,%warp,{16*stride}; mov.u32 %addr,scratch; add.u32 %base,%base,%addr;
// Each lane copies four halfwords. Each warp owns two 8x8 matrices.
mul.lo.u32 %idx,%thread,4;
'''+ '\n'.join(f'''add.u32 %src,%idx,{j}; mul.wide.u32 %off,%src,2; add.u64 %p,%in,%off;
ld.global.u16 %v,[%p]; add.u32 %src,%lane,{j*32}; shr.u32 %row,%src,3;
and.b32 %col,%src,7; shl.b32 %col,%col,1; mad.lo.u32 %addr,%row,{stride},%col;
add.u32 %addr,%base,%addr; st.shared.u16 [%addr],%v;''' for j in range(4)) + f'''
bar.sync 0;
and.b32 %row,%lane,15; mul.lo.u32 %row,%row,5; and.b32 %row,%row,15;
mad.lo.u32 %addr,%row,{stride},%base;
{op}
mul.wide.u32 %off,%thread,8; add.u64 %out,%out,%off;
st.global.u32 [%out],%d0; st.global.u32 [%out+4],%d1; ret;
}}'''


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--zluda',type=Path,default=Path('/tmp/mc-unchanged-translators/zluda-v7/zluda/libcuda.so'));args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    report=dict(passed=False,checks=[],scope=__doc__,sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(__file__).with_name('lower_ldmatrix.py'))})
    d=None
    try:
        d=Driver(args.zluda);report['device']=d.name
        rng=np.random.default_rng(310131)
        for stride in (16,32,48):
            for reference in (False,True):
                source=kernel(stride,reference).replace(';',';\n');changed,n=lower(source);assert n==(0 if reference else 1)
                (args.out/f'stride-{stride}-reference-{int(reference)}.ptx').write_text(changed)
                fn,_=d.module(changed.encode(),'matrix_load')
                for block in (32,128,256):
                    warps=block//32; values=rng.integers(0,65536,(warps,16,8),dtype='<u2')
                    # Copy kernel transposes its four/lane input scheduling into shared memory.
                    packed=values.reshape(warps,4,32).transpose(0,2,1).copy()
                    expected=np.empty((warps,32,2),dtype='<u4')
                    for lane in range(32):
                        for matrix in range(2):
                            r=matrix*8+(lane%4)*2; col=lane//4
                            expected[:,lane,matrix]=values[:,r*5%16,col].astype('<u4') | (values[:,(r+1)*5%16,col].astype('<u4')<<16)
                    first=len(d.allocations)
                    try:
                        data=[packed.tobytes(),bytes(block*8+16)];params=[d.allocate(x) for x in data]
                        d.launch(fn,params,(1,1,1),block=block);d.call('cuCtxSynchronize')
                        assert d.read_checked(params[0])==data[0]
                        output=d.read_checked(params[1]);assert output[-16:]==bytes(16)
                        assert output[:-16]==expected.tobytes(),(stride,reference,block)
                        report['checks'].append(dict(stride=stride,reference=reference,block=block,cpu_exact=True,guards_and_inputs=True))
                    finally:
                        while len(d.allocations)>first:
                            ptr,_,_=d.allocations.pop();d.call('cuMemFree_v2',ptr)
        report['passed']=True
    except BaseException as exc:report['error']=repr(exc);raise
    finally:
        if d:d.close()
        (args.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,cases=len(report['checks']))))


if __name__=='__main__':main()
