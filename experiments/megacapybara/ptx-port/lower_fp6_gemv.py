#!/usr/bin/env python3
"""Explicit scalar reconstruction of small GEMV over original native FP6 packing.

Avoids warp collectives and shared staging; retains the original eleven-argument
ABI, output tiling and split-K atomic mode. Performance is not its purpose.
Only the two recovered FP6 formats and small-GEMV entry families are accepted.
"""
import re
from lower_mxf import decode


def reconstruct(source,symbol):
    match=re.search(r'14mx_gemv_kernelILNS0_8MxFormatE([23])ELi([12])EE',symbol)
    if not match:raise ValueError('Not a recovered small FP6 GEMV entry')
    kind='e2m3' if match[1]=='2' else 'e3m2'
    params=re.findall(r'\.param\s+\.u(?:32|64)(?:\s+\.ptr\s+\.align\s+\d+)?\s+(\S+?)(?:,|\s*\))',source[:source.index('{')])
    if len(params)!=11:raise ValueError(('Unexpected parameter list',params))
    head=source[:source.index('{')]
    lines=['{',
      '.reg .b64 %sp<16>;', '.reg .b32 %si<60>;', '.reg .f32 %sf<8>;', '.reg .pred %test;',
      '.reg .b32 %mx_v,%mx_e,%mx_m,%mx_bits,%mx_tmp,%mx_sign;',
      '.reg .f32 %mx_norm,%mx_sub; .reg .pred %mx_p;']
    lines += [f'ld.param.u64 %sp{i}, [{params[i]}];' for i in range(5)]
    lines += [f'ld.param.u32 %si{i}, [{params[i+5]}];' for i in range(6)]
    lines += '''
mov.u32 %si6, %tid.x;
mov.u32 %si7, %ctaid.x;
add.u32 %si8, %si1, 127;
shr.u32 %si8, %si8, 7;
div.u32 %si9, %si7, %si8;
rem.u32 %si10, %si7, %si8;
and.b32 %si11, %si6, 127;
mad.lo.u32 %si11, %si10, 128, %si11;
setp.ge.u32 %test, %si11, %si1;
@%test bra SCALAR_DONE;
shr.u32 %si12, %si6, 7;
mul.lo.u32 %si13, %si9, %si3;
add.u32 %si14, %si13, %si3;
min.u32 %si14, %si14, %si2;
SCALAR_ROW:
setp.ge.u32 %test, %si12, %si0;
@%test bra SCALAR_DONE;
mov.f32 %sf0, 0f00000000;
mov.f32 %sf1, 0f00000000;
mov.u32 %si15, %si13;
SCALAR_K:
setp.ge.u32 %test, %si15, %si14;
@%test bra SCALAR_STORE;
// Original sixteen-row by128-K FP6 tiles:48 bytes per lane.
shr.u32 %si16, %si11, 4;
shr.u32 %si17, %si2, 7;
shr.u32 %si18, %si15, 7;
mad.lo.u32 %si19, %si16, %si17, %si18;
mul.lo.u32 %si19, %si19, 1536;
and.b32 %si20, %si11, 7;
and.b32 %si21, %si15, 15;
shr.u32 %si21, %si21, 2;
mad.lo.u32 %si20, %si20, 4, %si21;
mad.lo.u32 %si19, %si20, 48, %si19;
and.b32 %si22, %si15, 127;
shr.u32 %si22, %si22, 5;
shl.b32 %si22, %si22, 4;
and.b32 %si23, %si15, 16;
shr.u32 %si23, %si23, 3;
and.b32 %si24, %si11, 8;
shr.u32 %si24, %si24, 3;
add.u32 %si23, %si23, %si24;
mad.lo.u32 %si22, %si23, 4, %si22;
and.b32 %si25, %si15, 3;
add.u32 %si22, %si22, %si25;
mul.lo.u32 %si22, %si22, 6;
shr.u32 %si26, %si22, 3;
add.u32 %si19, %si19, %si26;
cvt.u64.u32 %sp5, %si19;
add.u64 %sp5, %sp0, %sp5;
ld.global.u8 %si27, [%sp5];
and.b32 %si28, %si22, 7;
setp.le.u32 %test, %si28, 2;
@%test bra SCALAR_ONE_BYTE;
ld.global.u8 %si29, [%sp5+1];
shl.b32 %si29, %si29, 8;
or.b32 %si27, %si27, %si29;
SCALAR_ONE_BYTE:
shr.u32 %si27, %si27, %si28;
'''.strip().splitlines()
    lines+=decode('%si27','%sf2',kind,0)
    lines+='''
// Original packed weight scales,128 bytes per sixteen-row by256-K tile.
shr.u32 %si17, %si2, 8;
shr.u32 %si18, %si15, 8;
mad.lo.u32 %si19, %si16, %si17, %si18;
shl.b32 %si19, %si19, 7;
and.b32 %si20, %si11, 7;
shl.b32 %si20, %si20, 2;
and.b32 %si21, %si15, 128;
shr.u32 %si21, %si21, 6;
add.u32 %si20, %si20, %si21;
add.u32 %si20, %si20, %si24;
shr.u32 %si21, %si15, 5;
and.b32 %si21, %si21, 3;
mad.lo.u32 %si19, %si20, 4, %si19;
add.u32 %si19, %si19, %si21;
cvt.u64.u32 %sp5, %si19;
add.u64 %sp5, %sp1, %sp5;
ld.global.u8 %si30, [%sp5];
// FP8 activations and their unpermuted row-major block scales.
mad.lo.u32 %si31, %si12, %si2, %si15;
cvt.u64.u32 %sp6, %si31;
add.u64 %sp6, %sp2, %sp6;
ld.global.u8 %si32, [%sp6];
shr.u32 %si31, %si31, 5;
cvt.u64.u32 %sp7, %si31;
add.u64 %sp7, %sp3, %sp7;
ld.global.u8 %si33, [%sp7];
'''.strip().splitlines()
    lines+=decode('%si32','%sf3','e4m3',0)
    for scale_reg,dest in (('%si30','%sf4'),('%si33','%sf5')):
        lines += [f'shl.b32 %mx_bits, {scale_reg}, 23;',f'setp.eq.u32 %mx_p, {scale_reg}, 0;',
          'selp.b32 %mx_bits, 0x00400000, %mx_bits, %mx_p;',f'setp.eq.u32 %mx_p, {scale_reg}, 255;',
          'selp.b32 %mx_bits, 0x7fc00000, %mx_bits, %mx_p;',f'mov.b32 {dest}, %mx_bits;']
    lines+='''
mul.rn.f32 %sf2, %sf2, %sf4;
mul.rn.f32 %sf3, %sf3, %sf5;
fma.rn.f32 %sf1, %sf2, %sf3, %sf1;
add.u32 %si15, %si15, 1;
and.b32 %si34, %si15, 255;
setp.ne.u32 %test, %si34, 0;
@%test bra SCALAR_K;
add.rn.f32 %sf0, %sf0, %sf1;
mov.f32 %sf1, 0f00000000;
bra SCALAR_K;
SCALAR_STORE:
add.rn.f32 %sf0, %sf0, %sf1;
mad.lo.u32 %si35, %si12, %si1, %si11;
mul.wide.u32 %sp8, %si35, 4;
add.u64 %sp8, %sp4, %sp8;
setp.ne.u32 %test, %si4, 0;
@%test bra SCALAR_ATOMIC;
st.global.f32 [%sp8], %sf0;
bra SCALAR_NEXT;
SCALAR_ATOMIC:
atom.global.add.f32 %sf6, [%sp8], %sf0;
SCALAR_NEXT:
add.u32 %si12, %si12, 2;
bra SCALAR_ROW;
SCALAR_DONE:
ret;
}
'''.strip().splitlines()
    return head+'\n'.join(lines)+'\n'
