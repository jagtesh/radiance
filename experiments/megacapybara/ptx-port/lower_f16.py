#!/usr/bin/env python3
"""Explicit scalar m16n8k16 FP16 MMA fallback for AMD verification kernels.

NVIDIA PTX ISA fragment layout:
https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float
Serial FP32 FMA, without a native hardware MMA rounding parity claim.
"""
import re

OPCODE='mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32'
PATTERN=re.compile(re.escape(OPCODE)+r'\s+\{([^}]+)\},\s*\{([^}]+)\},\s*\{([^}]+)\},\s*\{([^}]+)\}\s*;')


def lower_one(match):
    d,a,b,c=([r.strip() for r in s.split(',')] for s in match.groups())
    if list(map(len,(d,a,b,c)))!=[4,4,2,4]:raise ValueError('Unsupported FP16 fragment shape')
    if any(not re.fullmatch(r'%[A-Za-z0-9_$]+',r) for v in (d,a,b,c) for r in v):raise ValueError('Explicit registers required')
    lines=['{ // Explicit FP16 gather/convert and serial FP32 FMA.',
      '.reg .b32 %mh_lane,%mh_group,%mh_col,%mh_sa,%mh_sb,%mh_src,%mh_bits;',
      '.reg .b16 %mh_half; .reg .f32 %mh_acc<4>; .reg .f32 %mh_a<2>; .reg .f32 %mh_b<2>;',
      'mov.u32 %mh_lane, %laneid;','and.b32 %mh_group, %mh_lane, 28;',
      'and.b32 %mh_col, %mh_lane, 3;','shl.b32 %mh_col, %mh_col, 3;']
    lines += [f'mov.f32 %mh_acc{i}, {c[i]};' for i in range(4)]
    for k in range(16):
        lines += [f'add.u32 %mh_sa, %mh_group, {(k%8)//2};']
        for h in range(2):
            lines += [f'shfl.sync.idx.b32 %mh_src, {a[2*(k//8)+h]}, %mh_sa, 31, -1;',
                      f'bfe.u32 %mh_bits, %mh_src, {(k%2)*16}, 16;',
                      'cvt.u16.u32 %mh_half, %mh_bits;',f'cvt.f32.f16 %mh_a{h}, %mh_half;',
                      f'add.u32 %mh_sb, %mh_col, {(k%8)//2+4*h};',
                      f'shfl.sync.idx.b32 %mh_src, {b[k//8]}, %mh_sb, 31, -1;',
                      f'bfe.u32 %mh_bits, %mh_src, {(k%2)*16}, 16;',
                      'cvt.u16.u32 %mh_half, %mh_bits;',f'cvt.f32.f16 %mh_b{h}, %mh_half;']
        for r in range(2):
            for col in range(2):
                i=2*r+col;lines += [f'fma.rn.f32 %mh_acc{i}, %mh_a{r}, %mh_b{col}, %mh_acc{i};']
    return '\n'.join(lines+[f'mov.f32 {d[i]}, %mh_acc{i};' for i in range(4)]+['}'])


def lower(text):
    if re.search(r'%mh_\w+',text):raise ValueError('Reserved scratch namespace is in use')
    if re.search(r'@!?%\w+\s+'+re.escape(OPCODE),text):raise ValueError('Predicated FP16 MMA unsupported')
    result,count=PATTERN.subn(lower_one,text)
    if OPCODE in result:raise ValueError('Unrecognized FP16 MMA remains')
    return result,count
