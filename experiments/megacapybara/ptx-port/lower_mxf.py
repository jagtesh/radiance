#!/usr/bin/env python3
"""Explicit finite-operand scalar fallback for recovered MX block-scaled MMA.

Layout and scale selectors: NVIDIA PTX ISA, mma.m16n8k32 and Block Scaling
https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma
Serial FP32 accumulation is deliberate; native NVIDIA MMA rounding is not claimed.
"""
import re

PREFIX='mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.'
TYPES={'e2m1':(2,1,1),'e4m3':(4,3,7),'e3m2':(3,2,3),'e2m3':(2,3,1)}
PATTERN=re.compile(re.escape(PREFIX)+r'(e\dm\d)\.(e\dm\d)\.f32\.ue8m0\s+'+
 r'\{([^}]+)\},\s*\{([^}]+)\},\s*\{([^}]+)\},\s*\{([^}]+)\},\s*'
 r'(%\w+),\s*\{(\d+),\s*(\d+)\},\s*(%\w+),\s*\{(\d+),\s*(\d+)\}\s*;')


def decode(src,dest,kind,shift):
    e,m,bias=TYPES[kind];width=e+m+1
    # mxf8f6f4 E2M1 uses the central four bits of each byte, unlike FP6.
    if kind=='e2m1':shift += 2
    lines=[f'bfe.u32 %mx_v, {src}, {shift}, {width};',
           f'and.b32 %mx_m, %mx_v, {(1<<m)-1};',f'bfe.u32 %mx_e, %mx_v, {m}, {e};',
           f'add.u32 %mx_bits, %mx_e, {127-bias};','shl.b32 %mx_bits, %mx_bits, 23;',
           f'shl.b32 %mx_tmp, %mx_m, {23-m};','or.b32 %mx_bits, %mx_bits, %mx_tmp;',
           'mov.b32 %mx_norm, %mx_bits;','cvt.rn.f32.u32 %mx_sub, %mx_m;',
           f'mul.rn.f32 %mx_sub, %mx_sub, {float(2**(1-bias-m)):.12f};',
           'setp.eq.u32 %mx_p, %mx_e, 0;',f'selp.f32 {dest}, %mx_sub, %mx_norm, %mx_p;',
           f'and.b32 %mx_sign, %mx_v, {1<<(width-1)};',f'shl.b32 %mx_sign, %mx_sign, {32-width};',
           f'mov.b32 %mx_bits, {dest};','or.b32 %mx_bits, %mx_bits, %mx_sign;',f'mov.b32 {dest}, %mx_bits;']
    if kind=='e4m3':
        lines += ['and.b32 %mx_tmp, %mx_v, 127;','setp.eq.u32 %mx_p, %mx_tmp, 127;',
                  f'selp.b32 %mx_bits, 0x7fc00000, %mx_bits, %mx_p;',f'mov.b32 {dest}, %mx_bits;']
    return lines


def scale(src,dst,lane,byte):
    return [f'shfl.sync.idx.b32 %mx_v, {src}, {lane}, 31, -1;',
            f'bfe.u32 %mx_v, %mx_v, {byte*8}, 8;','shl.b32 %mx_bits, %mx_v, 23;',
            'setp.eq.u32 %mx_p, %mx_v, 0;','selp.b32 %mx_bits, 0x00400000, %mx_bits, %mx_p;',
            'setp.eq.u32 %mx_p, %mx_v, 255;','selp.b32 %mx_bits, 0x7fc00000, %mx_bits, %mx_p;',
            f'mov.b32 {dst}, %mx_bits;']


def lower_one(match):
    at,bt,ds,aa,bb,cs,sa,ba,ta,sb,bs,tb=match.groups()
    if at not in TYPES or bt not in TYPES:raise ValueError('Unsupported MX operand format')
    d,a,b,c=([r.strip() for r in v.split(',')] for v in (ds,aa,bb,cs))
    if list(map(len,(d,a,b,c)))!=[4,4,2,4]:raise ValueError('Unsupported MX fragment shape')
    if any(not re.fullmatch(r'%[A-Za-z0-9_$]+',r) for v in (d,a,b,c) for r in v):raise ValueError('Explicit registers required')
    ba,ta,bs,tb=map(int,(ba,ta,bs,tb))
    if ba>3 or bs>3 or ta>1 or tb>3:raise ValueError('Invalid MX scale selector')
    lines=['{ // Explicit MX operand decode, warp gathers, scale selection and serial FP32 FMA.',
      '.reg .b32 %mx_lane,%mx_group,%mx_col,%mx_sa,%mx_sb,%mx_src,%mx_v,%mx_e,%mx_m,%mx_bits,%mx_tmp,%mx_sign;',
      '.reg .f32 %mx_acc<4>; .reg .f32 %mx_a<2>; .reg .f32 %mx_b<2>;',
      '.reg .f32 %mx_as<2>; .reg .f32 %mx_bs<2>; .reg .f32 %mx_norm,%mx_sub; .reg .pred %mx_p;',
      'mov.u32 %mx_lane, %laneid;','and.b32 %mx_group, %mx_lane, 28;',
      'and.b32 %mx_col, %mx_lane, 3;','shl.b32 %mx_col, %mx_col, 3;']
    lines += [f'mov.f32 %mx_acc{i}, {c[i]};' for i in range(4)]
    for h in range(2):
        lines += [f'add.u32 %mx_sa, %mx_group, {2*ta+h};']+scale(sa,f'%mx_as{h}','%mx_sa',ba)
        lines += [f'add.u32 %mx_sb, %mx_col, {tb+4*h};']+scale(sb,f'%mx_bs{h}','%mx_sb',bs)
    for k in range(32):
        lines += [f'add.u32 %mx_sa, %mx_group, {(k%16)//4};']
        for h in range(2):
            lines += [f'shfl.sync.idx.b32 %mx_src, {a[2*(k//16)+h]}, %mx_sa, 31, -1;']+decode('%mx_src',f'%mx_a{h}',at,(k%4)*8)
            lines += [f'mul.rn.f32 %mx_a{h}, %mx_a{h}, %mx_as{h};']
            lines += [f'add.u32 %mx_sb, %mx_col, {(k%16)//4+4*h};',
                      f'shfl.sync.idx.b32 %mx_src, {b[k//16]}, %mx_sb, 31, -1;']+decode('%mx_src',f'%mx_b{h}',bt,(k%4)*8)
            lines += [f'mul.rn.f32 %mx_b{h}, %mx_b{h}, %mx_bs{h};']
        for row in range(2):
            for col in range(2):
                i=row*2+col;lines += [f'fma.rn.f32 %mx_acc{i}, %mx_a{row}, %mx_b{col}, %mx_acc{i};']
    return '\n'.join(lines+[f'mov.f32 {d[i]}, %mx_acc{i};' for i in range(4)]+['}'])


def lower(text):
    if re.search(r'%mx_\w+',text):raise ValueError('Reserved scratch namespace is in use')
    if re.search(r'@!?%\w+\s+'+re.escape(PREFIX),text):raise ValueError('Predicated MX MMA unsupported')
    result,count=PATTERN.subn(lower_one,text)
    if PREFIX in result:raise ValueError('Unrecognized MX MMA remains')
    if count:
        # Immutable weight loads: retain .nc, vector shape, address and values.
        # These NVIDIA cache placement/eviction hints have no functional effect.
        result=re.sub(r'ld\.global\.nc\.L1::no_allocate\.L2::cache_hint\.v4\.u32\s+'
                      r'(\{[^}]+\}),\s*(\[[^]]+\]),\s*%\w+\s*;',
                      r'ld.global.nc.v4.u32 \1, \2;',result)
        # The async copy itself and its group/wait operations remain intact.
        result=re.sub(r'cp\.async\.(cg|ca)\.shared\.global\.L2::cache_hint\s+'
                      r'(\[[^]]+\]),\s*(\[[^]]+\]),\s*(4|8|16),\s*%\w+\s*;',
                      r'cp.async.\1.shared.global \2, \3, \4;',result)
    return result,count
